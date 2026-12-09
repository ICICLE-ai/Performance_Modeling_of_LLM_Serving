"""Cross-DP sync via a single POSIX shared-memory segment.

Each DP process (EngineCore_DP{i}) publishes a distilled SchedulerOutput
summary for the current iteration into its own slot, then busy-waits until
every peer DP has done the same. After the barrier releases, every DP
holds an identical world view: `{dp_rank: distilled_scheduler_output}`.

Layout of the shared memory segment (fixed at creation):

    ┌─── header ────┐   int64[dp_size]   per-DP iteration counter
    ┌─── payload ───┐   bytes[dp_size][SLOT_BYTES]   per-DP JSON blob
                              │
                              └── each slot = [ 4-byte length ][ JSON bytes ]

Write-ordering discipline (so readers never see a torn payload):
    1. Writer serializes payload → writes into ITS OWN slot.
    2. Writer bumps ITS OWN counter last (memory_order_release-ish; Python
       GIL + the sequence of shm.buf writes gives us acquire/release for
       free on x86-64).
    3. Reader spins on peers' counters, then reads payload only after
       observing counter >= expected iteration.

Naming: `vllm_sim_{parent_pid}`. All DP subprocesses share the same
parent (the APIServer), so this uniquely names one run.
"""

from __future__ import annotations

import atexit
import json
import os
import struct
import time
from multiprocessing.shared_memory import SharedMemory
from typing import Any


# ── Layout constants ────────────────────────────────────────────────────
# The header holds TWO int64 arrays: `pub[i]` = highest iteration DP i has
# PUBLISHED so far; `read[i]` = highest iteration DP i has FINISHED READING.
# Two-phase barrier prevents fast DPs from overwriting their payload slot
# before slower peers have finished reading it (writer-catches-reader race).
_COUNTER_BYTES = 8            # int64 per counter
_HEADERS_PER_DP = 2           # pub_counter + read_counter
# Per-DP payload buffer (upper bound). Sized for the per-step scheduler
# summary: grows with the number of in-flight requests on ONE engine (req-id
# lists). 32 KB overflowed at DP=1 with 256+ concurrent reqs (all prompts on
# one engine) — 512 KB gives ~16x headroom for max_num_seqs=1024 workloads.
_PAYLOAD_SLOT_BYTES = 512_000


# ── Module-level state (per-process, re-initialized on first attach) ────
_shm: SharedMemory | None = None
_dp_size: int = 0
_dp_rank: int = 0
_my_iter: int = 0


# ── Segment naming / sizing ─────────────────────────────────────────────

def _shm_name() -> str:
    # Both DP subprocesses share the same parent PID (the APIServer), so
    # this reliably resolves to the same name in both.
    return f"vllm_sim_{os.getppid()}"


def _total_shm_size(dp_size: int) -> int:
    return dp_size * (_HEADERS_PER_DP * _COUNTER_BYTES + _PAYLOAD_SLOT_BYTES)


def _pub_counter_offset(dp_i: int) -> int:
    return dp_i * _COUNTER_BYTES


def _read_counter_offset(dp_i: int, dp_size: int) -> int:
    return dp_size * _COUNTER_BYTES + dp_i * _COUNTER_BYTES


def _payload_offset(dp_i: int, dp_size: int) -> int:
    return dp_size * _HEADERS_PER_DP * _COUNTER_BYTES + dp_i * _PAYLOAD_SLOT_BYTES


# ── Attach / init ───────────────────────────────────────────────────────

def _ensure_shm(dp_rank: int, dp_size: int) -> None:
    """Attach to (or create) the shared segment. Idempotent per process.

    Handles the multi-DP race where several EngineCore subprocesses call
    _ensure_shm nearly simultaneously — one of them wins the create,
    everyone else attaches. Robust for any dp_size ≥ 1.
    """
    global _shm, _dp_size, _dp_rank
    if _shm is not None:
        return
    _dp_size = dp_size
    _dp_rank = dp_rank
    name = _shm_name()
    size = _total_shm_size(dp_size)

    # DEBUG: one-shot print so we can see whether every DP subprocess
    # rendezvouses on the SAME shm name. If getppid() differs between the
    # two subprocesses, they land on different segments and the barrier
    # silently times out on every step → engine idles → no requests finish.
    print(f"[dp_state] pid={os.getpid()} ppid={os.getppid()} "
          f"dp_rank={dp_rank}/{dp_size} shm_name='{name}' size={size}",
          flush=True)

    # Race-safe attach-or-create loop. Handles three timing hazards:
    #   (1) Multiple DPs enter FileNotFoundError→create simultaneously —
    #       one wins with O_EXCL, losers get FileExistsError.
    #   (2) A DP tries to attach in the tiny window after another has
    #       shm_open'd but before ftruncate — mmap raises
    #       ValueError("cannot mmap an empty file").
    #   (3) A DP attaches during a size-mismatch cleanup+recreate window.
    import time as _t
    last_exc: Exception | None = None
    for _attempt in range(50):
        try:
            _shm = SharedMemory(name=name)
            # Reject a stale, undersized segment from a prior run.
            if _shm.size < size:
                try:
                    _shm.close()
                    _shm.unlink()
                except Exception:
                    pass
                _shm = None
                _t.sleep(0.0005)
                continue
            break
        except FileNotFoundError as e:
            last_exc = e
            try:
                # POSIX shm_open + ftruncate returns zero-initialised pages;
                # DO NOT memset here — a peer that attaches and writes its
                # counter while we're mid-memset would have its write
                # clobbered. (Prior "each DP only sees its own counter" bug.)
                _shm = SharedMemory(name=name, create=True, size=size)
                break
            except FileExistsError:
                _t.sleep(0.0005)
                continue
        except ValueError as e:
            # Peer shm_open'd but hasn't ftruncate'd yet → 0-byte file.
            last_exc = e
            _t.sleep(0.0005)
            continue
    if _shm is None:
        raise RuntimeError(
            f"dp_state: failed to attach/create shared memory '{name}' "
            f"after 50 attempts (last error: {last_exc})")

    # Register best-effort cleanup at process exit.
    atexit.register(cleanup)


# ── Slot access ─────────────────────────────────────────────────────────

def _read_pub_counter(dp_i: int) -> int:
    return struct.unpack_from("<q", _shm.buf, _pub_counter_offset(dp_i))[0]


def _write_pub_counter(dp_i: int, value: int) -> None:
    struct.pack_into("<q", _shm.buf, _pub_counter_offset(dp_i), value)


def _read_read_counter(dp_i: int) -> int:
    return struct.unpack_from("<q", _shm.buf, _read_counter_offset(dp_i, _dp_size))[0]


def _write_read_counter(dp_i: int, value: int) -> None:
    struct.pack_into("<q", _shm.buf, _read_counter_offset(dp_i, _dp_size), value)


def _write_payload(dp_i: int, data: bytes) -> None:
    off = _payload_offset(dp_i, _dp_size)
    if len(data) + 4 > _PAYLOAD_SLOT_BYTES:
        raise ValueError(
            f"payload too large: {len(data)} bytes > "
            f"{_PAYLOAD_SLOT_BYTES - 4} (per-DP slot). "
            f"Bump _PAYLOAD_SLOT_BYTES in dp_state.py.")
    struct.pack_into("<I", _shm.buf, off, len(data))
    _shm.buf[off + 4:off + 4 + len(data)] = data


def _read_payload(dp_i: int) -> bytes:
    off = _payload_offset(dp_i, _dp_size)
    length = struct.unpack_from("<I", _shm.buf, off)[0]
    return bytes(_shm.buf[off + 4:off + 4 + length])


# ── Public API ──────────────────────────────────────────────────────────

def next_iter() -> int:
    """Advance and return this DP's local iteration counter."""
    global _my_iter
    _my_iter += 1
    return _my_iter


def publish_and_await(
    dp_rank: int,
    dp_size: int,
    iteration: int,
    payload: dict,
    timeout_s: float = 5.0,
) -> dict[int, dict | None]:
    """Two-phase cross-DP barrier: publish `payload` for `iteration`, wait
    for every peer to publish, read the world, wait for every peer to
    finish reading, then return.

    The second wait prevents a fast DP from advancing to iteration N+1
    and overwriting its payload slot while a slower peer is still in the
    middle of reading iteration N's world snapshot.

    Barrier structure (per iteration):
        Phase A (publish)
          1. Write MY payload into MY slot.
          2. Wait until every DP's PUB counter reaches `iteration - 1`
             (peers have finished reading last iteration's payload — safe
             to overwrite this iteration's payload in memory).
          3. Bump MY pub_counter to `iteration`.
          4. Wait until every DP's pub_counter reaches `iteration`.
        Phase B (read)
          5. Read every peer's payload — all guaranteed to correspond to
             THIS iteration because no peer can overwrite until we bump
             read_counter.
          6. Bump MY read_counter to `iteration` (releases peers to advance).
    """
    _ensure_shm(dp_rank, dp_size)
    data = json.dumps(payload).encode("utf-8")
    deadline = time.monotonic() + timeout_s

    # ── Phase A ────────────────────────────────────────────────────────
    # A.1: Wait until every peer has finished reading the previous iteration.
    # (For iteration=1 this is trivially satisfied since read_counter=0 >= 0.)
    a1_hit_timeout = False
    while time.monotonic() < deadline:
        if all(_read_read_counter(i) >= iteration - 1 for i in range(dp_size)):
            break
        time.sleep(0)
    else:
        a1_hit_timeout = True
    # A.2: Write payload, then bump pub counter.
    _write_payload(dp_rank, data)
    _write_pub_counter(dp_rank, iteration)
    # A.3: Wait for peers to reach the same pub iteration.
    a3_hit_timeout = False
    while time.monotonic() < deadline:
        if all(_read_pub_counter(i) >= iteration for i in range(dp_size)):
            break
        time.sleep(0)
    else:
        a3_hit_timeout = True

    # DEBUG: loud when the barrier didn't rendezvous — silent timeouts
    # were the failure mode of the "engine seems alive but no requests
    # ever finish" investigation.
    if a1_hit_timeout or a3_hit_timeout:
        pubs = [_read_pub_counter(i) for i in range(dp_size)]
        reads = [_read_read_counter(i) for i in range(dp_size)]
        print(f"[dp_state] pid={os.getpid()} BARRIER TIMEOUT "
              f"iter={iteration} A1={a1_hit_timeout} A3={a3_hit_timeout} "
              f"pub_counters={pubs} read_counters={reads}", flush=True)

    # ── Phase B ────────────────────────────────────────────────────────
    # B.1: Read every peer's payload — safe because no peer can advance
    # past this iteration until we bump our read_counter.
    world: dict[int, dict | None] = {}
    for i in range(dp_size):
        if _read_pub_counter(i) >= iteration:
            try:
                world[i] = json.loads(_read_payload(i).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                world[i] = None
        else:
            world[i] = None

    # B.2: Signal that WE have finished reading iteration N.
    _write_read_counter(dp_rank, iteration)

    return world


# ═══ Second channel: per-DP rank_pred_lists exchange ═══════════════════════
# The predicted operator lists are far larger than the scheduler summary, so
# this uses its OWN segment + counters with a much bigger per-DP slot. Kept
# fully separate from the summary barrier above so the two never interfere.
_PRED_SLOT_BYTES = 4_000_000
_pred_shm: SharedMemory | None = None


def _pred_shm_name() -> str:
    return f"vllm_sim_pred_{os.getppid()}"


def _pred_pub_off(i: int) -> int:
    return i * _COUNTER_BYTES


def _pred_read_off(i: int, n: int) -> int:
    return n * _COUNTER_BYTES + i * _COUNTER_BYTES


def _pred_pay_off(i: int, n: int) -> int:
    return n * _HEADERS_PER_DP * _COUNTER_BYTES + i * _PRED_SLOT_BYTES


def _ensure_pred_shm(dp_rank: int, dp_size: int) -> None:
    """Attach/create the pred-exchange segment. Same race-safe dance as
    _ensure_shm, on a distinct name."""
    global _pred_shm
    if _pred_shm is not None:
        return
    name = _pred_shm_name()
    size = dp_size * (_HEADERS_PER_DP * _COUNTER_BYTES + _PRED_SLOT_BYTES)
    import time as _t
    last_exc: Exception | None = None
    for _attempt in range(50):
        try:
            _pred_shm = SharedMemory(name=name)
            if _pred_shm.size < size:
                try:
                    _pred_shm.close()
                    _pred_shm.unlink()
                except Exception:
                    pass
                _pred_shm = None
                _t.sleep(0.0005)
                continue
            break
        except FileNotFoundError as e:
            last_exc = e
            try:
                _pred_shm = SharedMemory(name=name, create=True, size=size)
                break
            except FileExistsError:
                _t.sleep(0.0005)
                continue
        except ValueError as e:
            last_exc = e
            _t.sleep(0.0005)
            continue
    if _pred_shm is None:
        raise RuntimeError(
            f"dp_state: failed to attach/create pred shm '{name}' "
            f"(last error: {last_exc})")
    atexit.register(_cleanup_pred)


def publish_and_await_pred(
    dp_rank: int,
    dp_size: int,
    iteration: int,
    payload: dict,
    timeout_s: float = 5.0,
) -> dict[int, dict | None]:
    """Two-phase cross-DP barrier for the rank_pred_lists payload — mirrors
    publish_and_await but on the dedicated pred segment. Returns
    {dp_rank: payload} for the given iteration."""
    _ensure_pred_shm(dp_rank, dp_size)
    b = _pred_shm.buf
    data = json.dumps(payload).encode("utf-8")
    if len(data) + 4 > _PRED_SLOT_BYTES:
        raise ValueError(
            f"pred payload too large: {len(data)} bytes > "
            f"{_PRED_SLOT_BYTES - 4} (per-DP slot). "
            f"Bump _PRED_SLOT_BYTES in dp_state.py.")
    deadline = time.monotonic() + timeout_s

    def _rd(i):
        return struct.unpack_from("<q", b, _pred_read_off(i, dp_size))[0]

    def _pb(i):
        return struct.unpack_from("<q", b, _pred_pub_off(i))[0]

    # Phase A.1: wait for peers to finish reading the previous iteration.
    while time.monotonic() < deadline:
        if all(_rd(i) >= iteration - 1 for i in range(dp_size)):
            break
        time.sleep(0)
    # A.2: write payload, then bump pub counter.
    off = _pred_pay_off(dp_rank, dp_size)
    struct.pack_into("<I", b, off, len(data))
    b[off + 4:off + 4 + len(data)] = data
    struct.pack_into("<q", b, _pred_pub_off(dp_rank), iteration)
    # A.3: wait for peers to publish this iteration.
    while time.monotonic() < deadline:
        if all(_pb(i) >= iteration for i in range(dp_size)):
            break
        time.sleep(0)

    # Phase B: read every peer's payload.
    world: dict[int, dict | None] = {}
    for i in range(dp_size):
        if _pb(i) >= iteration:
            o = _pred_pay_off(i, dp_size)
            ln = struct.unpack_from("<I", b, o)[0]
            try:
                world[i] = json.loads(bytes(b[o + 4:o + 4 + ln]).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                world[i] = None
        else:
            world[i] = None
    struct.pack_into("<q", b, _pred_read_off(dp_rank, dp_size), iteration)
    return world


def _cleanup_pred() -> None:
    global _pred_shm
    if _pred_shm is None:
        return
    try:
        _pred_shm.close()
    except Exception:
        pass
    try:
        _pred_shm.unlink()
    except Exception:
        pass
    _pred_shm = None


def summarize_scheduler_output(so: Any) -> dict:
    """Distill a SchedulerOutput into a small JSON-serializable summary
    suitable for the barrier payload. Small enough to fit in one slot even
    for large-batch steps."""
    total = int(getattr(so, "total_num_scheduled_tokens", 0))
    num_sched = {str(k): int(v)
                 for k, v in (getattr(so, "num_scheduled_tokens", {}) or {}).items()}

    new_reqs = []
    for r in getattr(so, "scheduled_new_reqs", None) or []:
        new_reqs.append({
            "req_id": str(r.req_id),
            "prompt_len": int(len(r.prompt_token_ids)),
            "num_computed_tokens": int(r.num_computed_tokens),
        })

    cached = getattr(so, "scheduled_cached_reqs", None)
    if cached is not None:
        cached_dump = {
            "req_ids": [str(x) for x in getattr(cached, "req_ids", []) or []],
            "num_computed_tokens": [
                int(x) for x in getattr(cached, "num_computed_tokens", []) or []],
        }
    else:
        cached_dump = {"req_ids": [], "num_computed_tokens": []}

    return {
        "total_num_scheduled_tokens": total,
        "num_scheduled_tokens": num_sched,
        "num_reqs": len(num_sched),
        "scheduled_new_reqs": new_reqs,
        "scheduled_cached_reqs": cached_dump,
    }


def cleanup() -> None:
    """Detach and (best-effort) unlink the shared segment. Multiple calls
    are safe; only the first that runs unlink() actually removes the entry
    from /dev/shm/."""
    global _shm
    _cleanup_pred()
    if _shm is None:
        return
    try:
        _shm.close()
    except Exception:
        pass
    try:
        _shm.unlink()
    except Exception:
        pass
    _shm = None
