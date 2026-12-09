"""InProcessExecutor — multi-rank simulation in one process.

Subclasses vLLM's UniProcExecutor:
  - Builds N=world_size in-process workers (one per global rank).
  - Overrides collective_rpc to dispatch each call sequentially across
    every worker, swapping the simulator's rank context before each
    one (so distributed stubs return rank-appropriate values).
  - Preserves vLLM's non_block / single_value / AsyncModelRunnerOutput
    contracts (per simulator_requirements.md §"What to patch at the
    executor layer").

Drop-in replacement for UniProcExecutor for the simulator's multi-rank
configs (TP > 1 and/or PP > 1).
"""

from __future__ import annotations

import concurrent.futures
import csv
import json
import os
import time
from pathlib import Path
from threading import Lock
from typing import Any

from vllm.v1.executor.uniproc_executor import UniProcExecutor
from vllm.v1.worker.worker_base import WorkerWrapperBase
from vllm.utils.network_utils import get_distributed_init_method, get_ip, get_open_port
from vllm.v1.outputs import AsyncModelRunnerOutput
from vllm.v1.serial_utils import run_method

from simulator_v001 import patches, dp_state, regressor_tools as rt
from simulator_v001.patches import set_rank_context

# Monotonic counter, incremented once per execute_model call in
# collective_rpc. Starts at 0 → the first forward pass gets step=1.
# Exposed to compute_rank_view via `patches.CURRENT_STEP` so a pure
# function doesn't need to know about module-level state.
_STEP_COUNTER = 0


def _next_step() -> int:
    """Advance and return the module-global step counter."""
    global _STEP_COUNTER
    _STEP_COUNTER += 1
    return _STEP_COUNTER


# ── Per-rank view logging ──
# performance_estimation appends each rank's view to
# `{SIM_OUTPUT_DIR}/rank_{rank}.csv`. Overridden by simulator.server via
# the `--sim-output-dir` CLI argument (or by tests reassigning this
# attribute) BEFORE the first performance_estimation() call. The default
# below is only used when the module is imported without such an override.
SIM_OUTPUT_DIR = Path(__file__).resolve().parent / "simulator_output"

# ── PER-CLUSTER regressors (tuning-iterator output) ─────────────────────
# When BOTH paths are set (server.py --cluster-model / --regressors-map),
# every step is assigned to its fwd-config cluster with the saved KMeans
# model and predicted with THAT cluster's regressor folder from the
# manifest (regressors_map.yml). Steps whose cluster has no manifest
# entry fall back to rt.REGRESSOR_FOLDER. Both files come from a tuning
# run: <run>/cluster/cluster_model.joblib + <run>/regressors_map.yml.
CLUSTER_MODEL_PATH: str | None = None
REGRESSORS_MAP_PATH: str | None = None
# view key providing each cluster-model feature column
_CLUSTER_FEATURE_VIEW_KEYS = {
    "num_tokens": "total_tokens",
    "num_reqs": "num_reqs",
    "total_kv_blocks": "atten_total_req_blocks",
    "global_total_tokens": "world_total_tokens",
}
_CLUSTER_CTX: dict | None = None      # lazy {model, manifest, calib}
# CLUSTER-LEVEL step-total calibration (server.py --cluster-calibration):
# path to a tuning run's cluster/summary.csv, whose per-cluster
# replay-vs-real error columns (time_pct_err_mean / energy_pct_err_mean,
# err = (replay − real)/real × 100) rescale the predicted step totals
# from REPLAY scale to REAL-server scale:
#   real ≈ replay / (1 + err_pct/100)  →  step totals ×= 1/(1+err/100).
# The tuning loop calibrates operator predictions to the REPLAY
# reference; this closes the remaining replay↔real-server gap
# (scheduler / cudagraph / overlap effects) PER CLUSTER, using the
# step's own cluster assignment. None → no calibration (raw
# replay-scale sums). Requires the per-cluster mode (CLUSTER_MODEL_PATH
# + REGRESSORS_MAP_PATH) for the cluster assignment.
CLUSTER_CALIBRATION_PATH: str | None = None
# CALIBRATION-ONLY clustering (server.py --calibration-cluster-model,
# built by build_calibration_clusters.py): when set, the calibration
# FACTORS come from THIS KMeans (any n_clusters) while the regressor
# selection keeps using CLUSTER_MODEL_PATH — the two clusterings are
# decoupled so the cluster calibration can be tested at different
# cluster counts (user request 2026-09-22).
CALIBRATION_CLUSTER_MODEL_PATH: str | None = None
_CALIBRATION_CTX: dict | None = None


def _assign_cluster(model: dict, view: dict, ctx: dict) -> int:
    """Nearest-center assignment (identical to KMeans.predict) for the
    view's features under one saved cluster model."""
    import numpy as _np
    x = _np.array([float(view.get(
        _CLUSTER_FEATURE_VIEW_KEYS.get(col, col), 0))
        for col in model["columns"]])
    centers = ctx.get("centers")
    if centers is None:
        centers = _np.asarray(model["kmeans"].cluster_centers_)
        ctx["centers"] = centers
    xs = (x - _np.asarray(model["mu"]).reshape(-1)) \
        / _np.asarray(model["sd"]).reshape(-1)
    return int(((xs - centers) ** 2).sum(axis=1).argmin())


def _load_calibration_table(path: str) -> dict:
    """{cluster_number: (time factor, energy factor)} from a summary
    csv with time_pct_err_mean / energy_pct_err_mean columns."""
    import pandas as _pd
    calib: dict[int, tuple[float, float]] = {}
    df = _pd.read_csv(path)
    for _, r in df.iterrows():
        te, ee = (float(r["time_pct_err_mean"]),
                  float(r["energy_pct_err_mean"]))
        calib[int(r["cluster_number"])] = (
            1.0 / (1.0 + te / 100.0) if te > -99 else 1.0,
            1.0 / (1.0 + ee / 100.0) if ee > -99 else 1.0)
    print(f"[sim] CLUSTER-LEVEL step-total calibration (replay→real) "
          f"from {path}: "
          + ", ".join(f"c{c}: t×{t:.3f} e×{e:.3f}"
                      for c, (t, e) in sorted(calib.items())),
          flush=True)
    return calib


def _step_cluster_info(view: dict) -> tuple[str | None, float, float]:
    """This step's (regressor folder, time calib, energy calib).

    Regressor folder: the TUNING run's clustering (CLUSTER_MODEL_PATH)
    → regressors_map.yml entry; None → caller falls back to the global
    rt.REGRESSOR_FOLDER.
    Calibration factors: from CLUSTER_CALIBRATION_PATH's table, keyed
    by the CALIBRATION clustering when CALIBRATION_CLUSTER_MODEL_PATH
    is set (decoupled cluster count), else by the tuning run's
    clustering. Factors default to 1.0 (no calibration)."""
    global _CLUSTER_CTX, _CALIBRATION_CTX
    if CLUSTER_MODEL_PATH is None or REGRESSORS_MAP_PATH is None:
        return None, 1.0, 1.0
    if _CLUSTER_CTX is None:
        import joblib
        import yaml
        _CLUSTER_CTX = {
            "model": joblib.load(CLUSTER_MODEL_PATH),
            "manifest": yaml.safe_load(open(REGRESSORS_MAP_PATH)) or {},
            "calib": ({} if CLUSTER_CALIBRATION_PATH is None
                      or CALIBRATION_CLUSTER_MODEL_PATH is not None
                      else _load_calibration_table(
                          CLUSTER_CALIBRATION_PATH)),
        }
    if (CALIBRATION_CLUSTER_MODEL_PATH is not None
            and _CALIBRATION_CTX is None):
        import joblib
        _CALIBRATION_CTX = {
            "model": joblib.load(CALIBRATION_CLUSTER_MODEL_PATH),
            "calib": (_load_calibration_table(CLUSTER_CALIBRATION_PATH)
                      if CLUSTER_CALIBRATION_PATH is not None else {}),
        }
    c = _assign_cluster(_CLUSTER_CTX["model"], view, _CLUSTER_CTX)
    folder = _CLUSTER_CTX["manifest"].get(f"cluster_{c}")
    if _CALIBRATION_CTX is not None:
        calibration_cluster = _assign_cluster(
            _CALIBRATION_CTX["model"], view, _CALIBRATION_CTX)
        tcal, ecal = _CALIBRATION_CTX["calib"].get(
            calibration_cluster, (1.0, 1.0))
    else:
        tcal, ecal = _CLUSTER_CTX["calib"].get(c, (1.0, 1.0))
    return folder, tcal, ecal

# Track which rank files have their header written this process — first
# call opens with the header, subsequent calls append data only.
_RANK_HEADER_WRITTEN: set[int] = set()
# Persistent per-rank CSV handles (see performance_estimation) — kept open
# for the process lifetime, flushed per row, closed at exit.
_RANK_FILES: dict = {}
_RANK_WRITERS: dict = {}
# Previous step's paced END wall-time (epoch µs) per global rank — the
# source of inter_step_gap(us) = this step's start − previous step's end,
# mirroring the real step profile's column. Empty for a rank's first step.
_LAST_STEP_END_US: dict = {}
# Previous step's CALIBRATED (real-scale) predicted step_time/step_energy
# per global rank — previous_step_power for the step-error calibration.
_LAST_STEP_TIME_ENERGY: dict = {}

# ── Per-shape step-error calibration (additional_regressors) ──────────────
# STEP_ERROR_REGRESSORS_PATH (server.py --step-error-regressors): a
# train_regressors.py output regressors/ folder holding step_errors_busy
# and inter_step_power models (and, when trained from a DP>1 profile,
# dummy_step_power for the zero-request dummy forwards). When set, each
# step's replay→real correction comes from the step's OWN shape instead
# of its cluster's constant:
#   gap power  = idle_power (first step: the server was idle before it)
#                | inter_step_power(previous step's calibrated power,
#                                   measured inter-step gap)
#   (te, ee)   = step_errors_busy(num_tokens, num_reqs, total_kv_blocks,
#                                 global_total_tokens, gap power)
#   factors    = 1/(1 + err/100) each — same semantics as the cluster
#                constants (the errors ARE replay-vs-real per step).
# The cluster factors stay as fallback when this path is unset or fails.
STEP_ERROR_REGRESSORS_PATH: str | None = None
_STEP_ERROR_CTX: dict | None = None


def _step_error_models():
    """Lazy-loaded {name: single-output estimators per target} for the
    step-error calibration; XGBoost ALWAYS (user rule — the RF twins
    cost ~30 ms per single-row predict)."""
    global _STEP_ERROR_CTX
    if _STEP_ERROR_CTX is None:
        import joblib as _joblib
        import json as _json
        import pandas as _pd
        folder = STEP_ERROR_REGRESSORS_PATH
        summary = _pd.read_csv(os.path.join(folder, "tunning_summary.csv"))
        ctx = {}
        # SIM_STEP_ERROR_MODEL names the error-model operator directly
        # (e.g. step_errors_busy_shape_only_energy_weighted); otherwise
        # SIM_STEP_ERROR_SHAPE_ONLY=1 picks the unweighted 4-feature
        # variant. "shape_only" in the name ⇒ no gap-power input (no
        # power-state chain — the self-fed chain collapses to a ~170 W
        # fixed point regardless of seed, measured 2026-09-21).
        error_model = os.environ.get("SIM_STEP_ERROR_MODEL")
        if not error_model:
            error_model = ("step_errors_busy_shape_only"
                           if os.environ.get("SIM_STEP_ERROR_SHAPE_ONLY")
                           == "1" else "step_errors_busy")
        shape_only = "shape_only" in error_model
        ctx["shape_only"] = shape_only
        # inter_step_power is ALWAYS loaded: gap energy is defined as
        # gap_time × predicted_gap_power in every mode (the error model
        # variant only decides whether gap power is also an error-model
        # FEATURE).
        wanted_models = [(error_model, ["time_pct_err", "energy_pct_err"]),
                         ("inter_step_power", ["inter_step_gap_power(w)"])]
        for name, targets in wanted_models:
            rows = summary[(summary["operator"] == name)
                           & (summary["model"] == "xgboost")]
            if rows.empty:
                raise KeyError(f"{name}: no xgboost row in {folder}")
            known = list(_json.loads(rows.iloc[0]["best_error"]).keys())
            model = _joblib.load(
                os.path.join(folder, f"{name}_xgboost.joblib"))
            ctx[name] = [model.estimators_[known.index(t)]
                         for t in targets]
        # uniform access key regardless of the chosen variant
        ctx["error_model"] = ctx[error_model]
        # dummy_step_power is OPTIONAL: it is trained on the profile's
        # num_reqs == 0 rows, which only DP>1 profiles have (a DP=1
        # server never runs dummy forwards) — folders trained from DP=1
        # profiles have no such model and dummy-step energy falls back
        # (see _dummy_step_power_w).
        dummy_rows = summary[(summary["operator"] == "dummy_step_power")
                             & (summary["model"] == "xgboost")]
        if dummy_rows.empty:
            ctx["dummy_step_power"] = None
        else:
            known = list(
                _json.loads(dummy_rows.iloc[0]["best_error"]).keys())
            model = _joblib.load(
                os.path.join(folder, "dummy_step_power_xgboost.joblib"))
            ctx["dummy_step_power"] = [
                model.estimators_[known.index("step_power(w)")]]
        # first-step gap-power seed: the training data has NO idle-entry
        # rows (rows without a usable gap are dropped; real ms-scale
        # gaps never decay to idle), so the idle floor is out of
        # distribution — SIM_SEED_GAP_POWER overrides it (e.g. the
        # training set's median ambient).
        seed = os.environ.get("SIM_SEED_GAP_POWER")
        ctx["seed_power"] = float(seed) if seed else rt._idle_power()
        _STEP_ERROR_CTX = ctx
        print(f"[sim] per-shape step-error calibration armed from "
              f"{folder} (first-step gap-power seed="
              f"{ctx['seed_power']} W)", flush=True)
    return _STEP_ERROR_CTX


def _predict_gap_power(view: dict, step_start_us: float) -> float | None:
    """Gap power (W) of the gap BEFORE this step: the inter_step_power
    model on the last step's CALIBRATED power + the measured gap (the
    seed power before a rank's first step). None on any failure."""
    try:
        import numpy as _np
        ctx = _step_error_models()
        gr = int(view["global_rank"])
        previous_end = _LAST_STEP_END_US.get(gr)
        previous_te = _LAST_STEP_TIME_ENERGY.get(gr)
        if previous_end is None or previous_te is None:
            return ctx["seed_power"]
        prev_time, prev_energy = previous_te
        prev_power = prev_energy / prev_time if prev_time else 0.0
        gap_us = max(step_start_us - previous_end, 1.0)
        est = ctx["inter_step_power"][0]
        gap_power = float(_np.asarray(est.predict(_np.asarray(
            [[prev_power, gap_us]], dtype=float))).reshape(-1)[0])
        return max(gap_power, 0.0)
    except Exception as error:
        print(f"[sim] gap-power prediction failed "
              f"({type(error).__name__}: {error})", flush=True)
        return None


def _dummy_step_power_w(gap_power_w: float,
                        step_time_us: float) -> float | None:
    """Power (W) of a DUMMY forward (num_reqs == 0) from the
    dummy_step_power model: inputs are the ambient gap power it starts
    at and its duration. None when the model is unavailable or fails
    (caller falls back)."""
    if STEP_ERROR_REGRESSORS_PATH is None:
        return None
    try:
        import numpy as _np
        ctx = _step_error_models()
        est = ctx.get("dummy_step_power")
        if est is None:
            return None
        power = float(_np.asarray(est[0].predict(_np.asarray(
            [[gap_power_w, step_time_us]], dtype=float))).reshape(-1)[0])
        return max(power, 0.0)
    except Exception as error:
        print(f"[sim] dummy-step power prediction failed "
              f"({type(error).__name__}: {error})", flush=True)
        return None


def _dummy_step_time_us() -> float | None:
    """The constant step time (µs) of an ALL-ways-idle dummy forward
    (case 2), measured from a real DP>1 step profile — env
    SIM_DUMMY_STEP_TIME_US; None when unset (case-2 steps are then
    skipped, the pre-2026-09-21 behavior)."""
    value = os.environ.get("SIM_DUMMY_STEP_TIME_US")
    return float(value) if value else None


def _step_error_factors(view: dict, step_start_us: float) -> tuple:
    """(time factor, energy factor, gap power W) for THIS step from its
    own shape and pre-step power state; None on any failure (caller
    keeps the cluster factors). The gap power also feeds the CSV's
    modeled inter_step_gap_energy(uj)."""
    try:
        import numpy as _np
        ctx = _step_error_models()
        # gap power is ALWAYS predicted by inter_step_power on the last
        # step's CALIBRATED power + the measured gap (seed before the
        # first step) — gap energy = gap time × this value in every
        # mode, and in chain mode it is also an error-model feature.
        gap_power = _predict_gap_power(view, step_start_us)
        if gap_power is None:
            return None
        features = [float(view.get("total_tokens", 0)),
                    float(view.get("num_reqs", 0)),
                    float(view.get("atten_total_req_blocks", 0)),
                    float(view.get("world_total_tokens", 0))]
        if not ctx["shape_only"]:
            features.append(gap_power)
        x = _np.asarray([features], dtype=float)
        te_est, ee_est = ctx["error_model"]
        te = float(_np.asarray(te_est.predict(x)).reshape(-1)[0])
        ee = float(_np.asarray(ee_est.predict(x)).reshape(-1)[0])
        # same guard as the cluster factors: a nonsense error near -100%
        # would explode the factor
        t_cal = 1.0 / (1.0 + te / 100.0) if te > -90 else 1.0
        e_cal = 1.0 / (1.0 + ee / 100.0) if ee > -90 else 1.0
        return t_cal, e_cal, gap_power
    except Exception as error:
        print(f"[sim] step-error calibration failed "
              f"({type(error).__name__}: {error}) — falling back to "
              f"cluster factors", flush=True)
        return None


def _close_rank_files() -> None:
    for f in _RANK_FILES.values():
        try:
            f.close()
        except Exception:
            pass
    _RANK_FILES.clear()
    _RANK_WRITERS.clear()


import atexit as _atexit_mod
_atexit_mod.register(_close_rank_files)

# SIM_PREDICT_DAEMON=1 → run the fused predict in a dedicated forked
# process (small and hot; the same code measured 5-10x slower inside
# this multi-GB engine process). One daemon per EngineCore, started
# lazily at the first step; falls back to in-process prediction if the
# daemon dies.
_PREDICT_DAEMON_ENABLED = os.environ.get("SIM_PREDICT_DAEMON") == "1"
_PREDICT_DAEMON: dict = {"proc": None, "conn": None, "dead": False}


def _predictor_connection(ordered_ops: list, vllm_config):
    """The live daemon pipe, starting the daemon on first use; None when
    disabled or dead (caller predicts in-process)."""
    if not _PREDICT_DAEMON_ENABLED or _PREDICT_DAEMON["dead"]:
        return None
    if _PREDICT_DAEMON["conn"] is None:
        import multiprocessing
        ctx = multiprocessing.get_context("fork")
        parent_conn, child_conn = ctx.Pipe()
        pc = vllm_config.parallel_config
        proc = ctx.Process(
            target=rt.predictor_daemon_loop,
            args=(child_conn, list(ordered_ops),
                  vllm_config.model_config.model,
                  vllm_config.model_config.hf_config,
                  (pc.data_parallel_size, pc.pipeline_parallel_size,
                   pc.tensor_parallel_size,
                   bool(getattr(pc, "enable_expert_parallel", False)))),
            daemon=True, name="sim_predictor")
        proc.start()
        child_conn.close()
        _PREDICT_DAEMON["proc"] = proc
        _PREDICT_DAEMON["conn"] = parent_conn
        print(f"[sim] predictor daemon started (pid={proc.pid})",
              flush=True)

        def _stop():
            try:
                parent_conn.send(None)
            except Exception:
                pass
            proc.terminate()
        _atexit_mod.register(_stop)
    return _PREDICT_DAEMON["conn"]


def _predict_via_daemon(conn, view: dict, step_index, step_folder):
    """One request/response on the daemon pipe; None on failure (the
    daemon is then marked dead and the caller predicts in-process)."""
    try:
        conn.send((view, step_index, step_folder))
        result = conn.recv()
    except Exception as error:
        print(f"[sim] predictor daemon lost ({type(error).__name__}) — "
              f"falling back to in-process prediction", flush=True)
        _PREDICT_DAEMON["dead"] = True
        return None
    if isinstance(result, Exception):
        raise result
    out, timing = result
    rt.LAST_TIMING.update(timing)
    return out


# SIM_STEP_TIMING=1 → accumulate a per-section wall-time breakdown of
# performance_estimation and print the running mean every 500 steps —
# diagnosis knob for the per-step computation budget.
_STEP_TIMING = os.environ.get("SIM_STEP_TIMING") == "1"
_TIMING_ACC = {"n": 0, "predict": 0.0, "sync": 0.0, "fill_csv": 0.0,
               "total": 0.0, "build_submit": 0.0, "wait": 0.0}


def _rank_csv_path(rank: int) -> Path:
    return SIM_OUTPUT_DIR / f"rank_{rank}.csv"


def _serialize_view_value(v: Any) -> Any:
    """Turn list/tuple values into a compact JSON string so they fit in a
    single CSV cell (matches the profiler convention like '[1, 1, 3646]').
    Scalars pass through unchanged."""
    if isinstance(v, (list, tuple)):
        return json.dumps(list(v))
    return v


def performance_estimation(
    scheduler_output,
    all_rank_views: dict[int, dict],
    all_dp_views: dict[int, dict | None] | None,
    vllm_config,
) -> None:
    """The simulator's per-step heart: predict this step's cost, pace the
    step to it, and log every rank's view.

    Called by InProcessExecutor.collective_rpc ONCE per step, AFTER all
    rank views are pre-computed and BEFORE any rank's mock execute_model
    runs. Per step it does, in order:

      1. COST MODEL (when a regressor folder / regressors map is
         configured; otherwise this stays a pure view logger):
         a. resolve the step's fwd-config cluster (_step_cluster_info,
            numpy nearest-center = KMeans.predict) → that cluster's
            regressor folder + replay→real calibration factors;
         b. per rank, build the per-operator inputs and predict each
            operator's (time_us, energy_uj) — the fused, pipelined
            rt.calculate_and_predict_operator_ordered_list (one x row
            per DISTINCT operator, XGBoost predicts through the raw
            C API on a small worker pool), or the optional predictor
            daemon (SIM_PREDICT_DAEMON=1);
         c. exchange the per-rank lists across DP engines (dp_state
            barrier; skipped for DP=1);
         d. splice per-rank `sync` waits at every collective
            (rt.sync_all_ranks_predicted_operator_ordered_list);
         e. sum each LOCAL rank's synced list into the view's
            step_time(us) / step_energy(uj), rescaled by the step's
            cluster calibration factors (replay scale → real-server
            scale; 1.0 when --cluster-calibration is unset).

      DUMMY steps (this DP scheduled 0 requests; is_dummy True in the
      CSV, DP>1 only — collective_rpc keeps skipping fully idle DP=1
      iterations, like the real DP=1 server):
        case 1 (another DP way is busy): time comes from the synced
          operator list as usual — the collectives wait for the
          slowest busy way — but the busy-trained calibration factors
          are skipped and the energy is replaced by time × the
          dummy_step_power prediction;
        case 2 (every way idle + SIM_DUMMY_STEP_TIME_US set): no
          prediction at all — time = that constant (measured from the
          real profile's all-ways-dummy steps), energy = constant ×
          the dummy_step_power prediction.

      2. PACE: sleep max(step_time - passed_time, 0), where step_time =
         this DP's pipeline wall-clock (sum over pp of the max over tp)
         and passed_time = everything this function already spent — so
         the forward cadence tracks the PREDICTED step time. When
         passed_time exceeds the prediction the step runs longer than
         predicted (no sleep can be negative); keeping this function
         cheap is therefore what makes small-step models reproducible
         (2.66 ms/step measured after the 2026-09-20 optimizations,
         vs PowerMoE's ~5 ms median real step).

      3. LOG (after the sleep, so the timestamps carry the paced wall
         window): append each rank's (augmented) view to
         {SIM_OUTPUT_DIR}/rank_{global_rank}.csv — one row per (rank,
         step), columns = compute_rank_view's keys plus the predicted
         step_time/step_energy AND the profiler-style wall timestamps
         step_start(us), step_end(us), inter_step_gap(us) (= this
         step's start − the same rank's previous step end; empty on
         the first step). List-valued columns stored as compact JSON
         strings; written through PERSISTENT per-rank handles
         (reopening per step cost ~1 ms on the shared filesystem),
         flushed per row, closed at process exit.

    SIM_STEP_TIMING=1 prints a running per-section breakdown (predict /
    sync / fill+csv, plus the predict stage's build/wait/task-exec) to
    the log every 500 steps.

    Args:
        scheduler_output: this DP's SchedulerOutput.
        all_rank_views: {local_rank: view_dict} for this DP's TP×PP workers.
        all_dp_views: {dp_rank: distilled_scheduler_output_summary} covering
                      every DP in the world (from the shared-memory barrier
                      in dp_state). None if barrier hasn't run for this step.
        vllm_config: full config.

    Returns nothing; its outputs are the rank CSV rows and the wall-clock
    pacing of the step.
    """
    if not all_rank_views:
        return

    _fn_start = time.perf_counter()
    # step_start like the real step profile: epoch µs at the moment the
    # step's processing begins (the profile stamps the forward's start)
    _step_start_us = time.time() * 1_000_000
    # ambient power (W) of the gap BEFORE this step, for the CSV's
    # modeled inter_step_gap_energy(uj): the idle floor by default,
    # refined by the inter_step_power model when the step-error
    # calibration is armed. None → column left empty.
    _gap_power = rt._idle_power()
    _gap_power_from_chain = False
    SIM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── DUMMY steps (this DP has ZERO scheduled requests) ─────────────
    # The real DP>1 server still runs a forward then (1-token dummy
    # batch); the profile records it with num_reqs == 0, is_dummy True.
    # Two cases:
    #   case 1 — at least one other DP way is busy: this way's time is
    #     decided by the slowest busy way (the operator-level sync
    #     below waits at every collective), and its energy is that
    #     time × the dummy_step_power prediction;
    #   case 2 — EVERY way is idle (world_total_tokens == 0): the real
    #     server runs back-to-back dummy forwards at a near-constant
    #     step time (measured: DP4 Qwen3-235B p20s0, 88 such steps,
    #     median 23362 µs, std 1460), so time = the
    #     SIM_DUMMY_STEP_TIME_US constant and energy = that constant ×
    #     the dummy_step_power prediction; NO operator prediction runs.
    # A DP=1 server never runs dummy forwards (its profiles hold zero
    # num_reqs == 0 rows) — collective_rpc keeps skipping those
    # iterations, so DP=1 never reaches here with 0 requests.
    _any_view = next(iter(all_rank_views.values()))
    _dummy_step = int(_any_view.get("total_tokens", 0) or 0) == 0
    _world_idle = int(_any_view.get("world_total_tokens", 0) or 0) == 0
    _dummy_const_us = _dummy_step_time_us() if _world_idle else None

    # Build this DP's per-rank predicted operator lists for the cost model.
    # Enabled once a regressor folder is configured (server.py
    # --regressor-folder); otherwise this stays a pure view logger. Keyed
    # "{dp}_{tp}_{pp}" (the sync_all_ranks_... contract). The operator ORDER is
    # rank-independent, so build it ONCE and reuse for every rank's input +
    # prediction pass. step_index = the global forward-step counter, so layer
    # ops pick span vs acc targets per N_SPAN_STEPS.
    rank_pred_lists: dict[str, list] = {}
    _t_cal = _e_cal = 1.0
    _t_cal_cluster = _e_cal_cluster = 1.0
    if _dummy_const_us is not None:
        # ── case-2 dummy step: every DP way idle ──────────────────────
        # Constant time from the real profile; power from the
        # dummy_step_power model on (ambient gap power, that time);
        # gap power from the chain when armed, else the idle floor.
        if STEP_ERROR_REGRESSORS_PATH is not None:
            _chain_gap_power = _predict_gap_power(_any_view,
                                                  _step_start_us)
            if _chain_gap_power is not None:
                _gap_power = _chain_gap_power
                _gap_power_from_chain = True
        _dummy_power = None
        if _gap_power is not None:
            _dummy_power = _dummy_step_power_w(_gap_power,
                                               _dummy_const_us)
        if _dummy_power is None:
            # no dummy_step_power model (folder trained from a DP=1
            # profile, or no regressors configured): the ambient gap
            # power stands in
            _dummy_power = _gap_power
        for view in all_rank_views.values():
            view["step_time(us)"] = _dummy_const_us
            view["step_energy(uj)"] = (
                _dummy_const_us * _dummy_power
                if _dummy_power is not None else 0.0)
    elif rt.REGRESSOR_FOLDER is not None or REGRESSORS_MAP_PATH is not None:
        ordered_ops = rt.generate_rank_ordered_operator_list(vllm_config)
        step_index = getattr(patches, "CURRENT_STEP", None)
        # per-cluster: the step's cluster (and thus folder + calibration
        # factors) is defined by the DP's batch features — identical
        # across this DP's TP/PP ranks, so resolve ONCE from any view.
        #   step_folder: the regressor folder of the step's fwd-config
        #     cluster (KMeans assignment → regressors_map.yml entry) —
        #     every operator of THIS step is predicted with that
        #     cluster's own specialist models; None (per-cluster mode
        #     off, or cluster not in the map) → the predict falls back
        #     to the global rt.REGRESSOR_FOLDER.
        #   _t_cal/_e_cal: the cluster's replay→real step-total
        #     calibration coefficients, 1/(1 + pct_err_mean/100) from
        #     cluster/summary.csv; 1.0 when --cluster-calibration is
        #     unset or the cluster has no entry.
        step_folder, _t_cal, _e_cal = _step_cluster_info(_any_view)
        if _dummy_step:
            # case-1 dummy: the calibration factors are trained on BUSY
            # steps only — a dummy forward keeps raw predictions (its
            # energy is overridden after the sync anyway)
            _t_cal = _e_cal = 1.0
        # per-shape step-error calibration replaces the cluster
        # constants when configured (see STEP_ERROR_REGRESSORS_PATH) —
        # user decision 2026-09-21: NO cluster calibration anywhere,
        # the shape model stands alone (the previous step's SHAPE-
        # calibrated power feeds the gap-power prediction). Note the
        # feedback sensitivity: the energy-error model is steeply
        # gap-power-dependent (−0.4%/W around 250–300 W), so the
        # calibrated energy influences its own next-step input.
        if STEP_ERROR_REGRESSORS_PATH is not None:
            if _dummy_step:
                # case-1 dummy: the busy error models don't apply —
                # only the gap-power chain runs (it feeds the gap
                # energy and the dummy-power prediction below)
                _chain_gap_power = _predict_gap_power(_any_view,
                                                      _step_start_us)
                if _chain_gap_power is not None:
                    _gap_power = _chain_gap_power
                    _gap_power_from_chain = True
            else:
                # SIM_GAP_POWER_ONLY=1 → run the gap-power chain (the
                # inter_step_power model on the last step's CALIBRATED
                # power + measured gap) for the gap-energy modeling, but
                # keep the CLUSTER factors for the busy-step calibration
                # (hybrid requested 2026-09-21).
                _gap_power_only = os.environ.get(
                    "SIM_GAP_POWER_ONLY") == "1"
                _factors = _step_error_factors(_any_view, _step_start_us)
                if _factors is not None:
                    _t_shape, _e_shape, _chain_gap_power = _factors
                    if not _gap_power_only:
                        _t_cal, _e_cal = _t_shape, _e_shape
                    if _chain_gap_power is not None:
                        # gap energy = gap_time × PREDICTED gap power,
                        # in every mode (inter_step_power on the last
                        # step's calibrated power)
                        _gap_power = _chain_gap_power
                        _gap_power_from_chain = True
        daemon_conn = _predictor_connection(ordered_ops, vllm_config)
        for view in all_rank_views.values():
            key = f"{view['dp_rank']}_{view['tp_rank']}_{view['pp_rank']}"
            # fused + pipelined: one x row per DISTINCT operator, predicts
            # overlapped with shape building (identical output to the
            # calculate_all... -> generate_predicted... pair). Via the
            # dedicated predictor process when enabled and alive.
            predicted = None
            if daemon_conn is not None:
                predicted = _predict_via_daemon(daemon_conn, dict(view),
                                                step_index, step_folder)
                if predicted is None:
                    daemon_conn = None      # died mid-run: in-process now
            if predicted is None:
                predicted = rt.calculate_and_predict_operator_ordered_list(
                    ordered_ops, vllm_config, view,
                    step_index=step_index, regressor_folder=step_folder)
            rank_pred_lists[key] = predicted

    _t_predict_done = time.perf_counter() if _STEP_TIMING else 0.0

    # Merge this DP's rank_pred_lists with every other DP's into the GLOBAL
    # map (keys "{dp}_{tp}_{pp}" are unique across DPs, so it's a plain union).
    # Each DP is a separate EngineCore process, so we exchange over the
    # dedicated cross-DP barrier (dp_state pred channel). DP=1 needs no
    # exchange; the cost model must be enabled (non-empty rank_pred_lists) for
    # all DPs to reach the barrier in lockstep.
    global_rank_pred_lists: dict[str, list] = dict(rank_pred_lists)
    if rank_pred_lists:
        pc = vllm_config.parallel_config
        if pc.data_parallel_size > 1:
            iteration = int(getattr(patches, "CURRENT_STEP", 0))
            world = dp_state.publish_and_await_pred(
                pc.data_parallel_rank, pc.data_parallel_size,
                iteration, rank_pred_lists)
            for peer in world.values():
                if peer:
                    global_rank_pred_lists.update(peer)

    # Align the ranks at every collective: splice per-rank `sync` waits into
    # each rank's list so that, at each comm op, an early rank waits for the
    # slowest one in its communication group (DP group for dispatch/combine/
    # coordinate, TP group for all_reduce/all_gather).
    synced_rank_pred_lists: dict[str, list] = {}
    if global_rank_pred_lists:
        synced_rank_pred_lists = \
            rt.sync_all_ranks_predicted_operator_ordered_list(
                global_rank_pred_lists)

    _t_sync_done = time.perf_counter() if _STEP_TIMING else 0.0

    # Add step_time / step_energy to each LOCAL rank's view by summing its
    # synced operator list (comm ops and sync waits included; None energy
    # counts as 0). step_time is µs, step_energy µJ. Written onto the view so
    # they flow through to the rank CSV below.
    for view in all_rank_views.values():
        key = f"{view['dp_rank']}_{view['tp_rank']}_{view['pp_rank']}"
        synced = synced_rank_pred_lists.get(key)
        if synced is not None:
            # calibration: rescale the replay-scale sums to REAL-server
            # scale — the per-shape factors when armed, else the
            # cluster constants (1.0 when --cluster-calibration unset).
            view["step_time(us)"] = _t_cal * sum(
                (op.get("time_us") or 0.0) for op in synced)
            view["step_energy(uj)"] = _e_cal * sum(
                (op.get("energy_uj") or 0.0) for op in synced)

    # case-1 dummy: the synced time already tracks the slowest BUSY way
    # (the collectives wait for it) — replace the ENERGY with that time
    # × the dummy_step_power prediction. Without the model (folder
    # trained from a DP=1 profile, or no regressors configured) the
    # cost-model energy stays as-is.
    if _dummy_step and _dummy_const_us is None and _gap_power is not None:
        for view in all_rank_views.values():
            st = view.get("step_time(us)")
            if st is None:
                continue
            _dummy_power = _dummy_step_power_w(_gap_power, st)
            if _dummy_power is not None:
                view["step_energy(uj)"] = st * _dummy_power

    # Wall-clock (µs) spent in this function so far — the cost-model work,
    # cross-DP barrier and sync all count against the step budget. (The
    # CSV rows are written AFTER the pacing sleep, so their step_end(us)
    # can record the step's true paced end.)
    passed_time = (time.perf_counter() - _fn_start) * 1_000_000

    if _STEP_TIMING:
        _now = time.perf_counter()
        _TIMING_ACC["n"] += 1
        _TIMING_ACC["predict"] += _t_predict_done - _fn_start
        _TIMING_ACC["sync"] += _t_sync_done - _t_predict_done
        _TIMING_ACC["fill_csv"] += _now - _t_sync_done
        _TIMING_ACC["total"] += _now - _fn_start
        _TIMING_ACC["build_submit"] += rt.LAST_TIMING["build_submit"]
        _TIMING_ACC["wait"] += rt.LAST_TIMING["wait"]
        _TIMING_ACC["task_exec"] = _TIMING_ACC.get("task_exec", 0.0) \
            + rt.LAST_TIMING.get("task_exec", 0.0)
        if _TIMING_ACC["n"] % 500 == 0:
            n = _TIMING_ACC["n"]
            print(f"[sim-timing] {n} steps, performance_estimation mean: "
                  f"predict {_TIMING_ACC['predict']/n*1000:.2f} ms "
                  f"(build+submit {_TIMING_ACC['build_submit']/n*1000:.2f}, "
                  f"wait {_TIMING_ACC['wait']/n*1000:.2f}, "
                  f"task-exec-sum "
                  f"{_TIMING_ACC.get('task_exec', 0.0)/n*1000:.2f}), "
                  f"sync {_TIMING_ACC['sync']/n*1000:.2f} ms, "
                  f"fill+csv {_TIMING_ACC['fill_csv']/n*1000:.2f} ms, "
                  f"total {_TIMING_ACC['total']/n*1000:.2f} ms",
                  flush=True)

    # step_time = the pipeline wall-clock for this DP: the PP stages run
    # sequentially (sum over pp), and within a stage the TP ranks run in
    # parallel so the stage is paced by its slowest rank (max over tp). Group
    # this DP's ranks by pp_rank, take the max per-rank step_time in each group,
    # then sum the group maxima. µs.
    _pp_max: dict = {}
    for view in all_rank_views.values():
        st = view.get("step_time(us)")
        if st is None:
            continue
        ppr = view["pp_rank"]
        _pp_max[ppr] = max(_pp_max.get(ppr, 0.0), st)
    step_time = sum(_pp_max.values())
    # case-2 dummy: the constant IS the whole step's wall time (a
    # per-rank value; summing it over pp stages would multiply it)
    if _dummy_const_us is not None:
        step_time = _dummy_const_us

    # Pace this step to the cost model's predicted wall-clock: sleep for the
    # predicted step_time MINUS the time already spent in this function (the
    # prediction, cross-DP barrier and sync), so the total forward cadence
    # ≈ step_time. Clamped at 0 when the function overhead already
    # exceeds the prediction. µs → s for time.sleep.
    sleep_time = max(step_time - passed_time, 0)

    time.sleep(sleep_time / 1_000_000)

    # ── Rank CSV rows, written AFTER the pacing sleep so the row carries
    # the step's real paced wall window, like the real step profile:
    #   step_start(us)      epoch µs when this step's processing began
    #   step_end(us)        epoch µs now, after the pacing sleep
    #   inter_step_gap(us)  this step's start − the SAME rank's previous
    #                       step end (empty on a rank's first step) —
    #                       identical semantics to the profiler column
    _step_end_us = time.time() * 1_000_000

    # Key files by GLOBAL rank (unique across all DP × TP × PP workers),
    # NOT by the local rank inside one EngineCore process. Otherwise each
    # DP engine's local rank_0 worker would append to the same rank_0.csv
    # and interleave rows from different DP slots.
    for view in all_rank_views.values():
        gr = int(view["global_rank"])
        previous_end = _LAST_STEP_END_US.get(gr)
        _LAST_STEP_END_US[gr] = _step_end_us
        if view.get("step_time(us)") is not None:
            # previous_step_power source for the NEXT step's gap-power
            # prediction (the step's calibrated = real-scale values)
            _LAST_STEP_TIME_ENERGY[gr] = (view["step_time(us)"],
                                          view["step_energy(uj)"])
        # gap energy = gap time × PREDICTED gap power (inter_step_power
        # regressor). NEVER the last step's power directly (user rule,
        # 2026-09-21). When no regressor is configured the idle power
        # is used; when neither exists the column stays empty.
        _rank_gap_power = _gap_power if _gap_power_from_chain else (
            rt._idle_power() if STEP_ERROR_REGRESSORS_PATH is None
            else None)

        # `world_total_tokens` was already stamped onto the view by
        # collective_rpc (no need to re-sum all_dp_views here). Reorder it to
        # sit RIGHT AFTER `total_tokens`; place the timestamps and
        # step_time(us)/step_energy(uj)/inter_step_gap(us) RIGHT AFTER
        # `step`, mirroring the real profile's column layout.
        wtt = view.get("world_total_tokens", 0)
        st = view.get("step_time(us)")
        se = view.get("step_energy(uj)")
        augmented: dict = {}
        for k, v in view.items():
            if k in ("world_total_tokens", "step_time(us)", "step_energy(uj)"):
                continue
            augmented[k] = v
            if k == "step":
                augmented["step_start(us)"] = round(_step_start_us, 1)
                augmented["step_end(us)"] = round(_step_end_us, 1)
                if st is not None:
                    augmented["step_time(us)"] = st
                    augmented["step_energy(uj)"] = se
                if previous_end is not None:
                    _gap_us = _step_start_us - previous_end
                    augmented["inter_step_gap(us)"] = round(_gap_us, 1)
                    # MODELED, unlike the profile's measured value:
                    # ambient gap power (the previous step's calibrated
                    # power; chain/idle fallback) × the wall gap
                    augmented["inter_step_gap_energy(uj)"] = (
                        round(_rank_gap_power * _gap_us, 1)
                        if _rank_gap_power is not None else "")
                else:
                    augmented["inter_step_gap(us)"] = ""
                    augmented["inter_step_gap_energy(uj)"] = ""
            if k == "total_tokens":
                augmented["world_total_tokens"] = wtt
                # like the profile's is_dummy: True on a zero-request
                # forward (case 1 and case 2)
                augmented["is_dummy"] = _dummy_step
        augmented.setdefault("world_total_tokens", wtt)
        augmented.setdefault("is_dummy", _dummy_step)

        # PERSISTENT per-rank file handle: reopening the CSV on every step
        # cost ~1 ms/step on the shared filesystem; a kept-open handle with
        # a flush per row is ~0.01 ms and the flush keeps every written
        # step on disk. Handles close at process exit (atexit below).
        writer = _RANK_WRITERS.get(gr)
        if writer is None:
            f = _rank_csv_path(gr).open("a", newline="")
            writer = csv.DictWriter(f, fieldnames=list(augmented.keys()))
            if gr not in _RANK_HEADER_WRITTEN:
                writer.writeheader()
                _RANK_HEADER_WRITTEN.add(gr)
            _RANK_FILES[gr] = f
            _RANK_WRITERS[gr] = writer
        writer.writerow({k: _serialize_view_value(v)
                         for k, v in augmented.items()})
        _RANK_FILES[gr].flush()
    

                        


def compute_rank_view(rank_coords: dict, scheduler_output, vllm_config) -> dict:
    """Pure function: what rank `rank_coords` sees on this scheduler tick.

    Derived from (rank_coords, scheduler_output, vllm_config) — no per-rank
    state needed, so it's safe to recompute or pre-compute. Used by Option B
    of the cross-rank visibility design (see comment in collective_rpc).

    Fields the returned dict must cover so a downstream simulator record
    matches the columns produced by the real online-server profiler
    (energy/timing columns are ignored — they belong to the profiler, not
    the simulator):

        step                      patches.CURRENT_STEP (module-level
                                  counter, 1-indexed; advanced once per
                                  execute_model call by collective_rpc)
        num_reqs                  len(scheduler_output.num_scheduled_tokens)
        total_tokens              sum over that dict
        world_total_tokens        INJECTED IN performance_estimation, NOT
                                  set here — sum of total_tokens across
                                  every DP engine for this step; comes
                                  from the shared-memory cross-DP barrier
                                  in dp_state.publish_and_await.

        atten_num_actual_tokens   total_tokens
        atten_seqlens_q           per-req query lengths
                                  (= values of num_scheduled_tokens)
        atten_seqused_k           per-req used-KV lengths
                                  (attn_metadata.seq_lens.tolist())
        atten_block_table_shape   attn_metadata.block_table.shape
                                  (typically (num_reqs, max_blocks_per_req))
        atten_req_blocks          per-req KV-block count:
                                    [ceil(sl / block_size)
                                     for sl in atten_seqused_k]
        atten_total_req_blocks    sum(atten_req_blocks) — the REAL number
                                  of KV-cache blocks in use this step
        atten_total_kv_blocks     KV-cache capacity
                                  (cache_config.num_gpu_blocks)

        global_rank               dp_rank * (tp_size * pp_size) + local_rank
                                  (unique across the whole DP × TP × PP
                                   world; each EngineCore's local rank
                                   space is offset by its DP slot)
        pp_rank                   rank_coords["pp_rank"]
        pp_size                   vllm_config.parallel_config.pipeline_parallel_size
        tp_rank                   rank_coords["tp_rank"]
        tp_size                   vllm_config.parallel_config.tensor_parallel_size
        dp_rank                   rank_coords["dp_rank"]
        dp_size                   vllm_config.parallel_config.data_parallel_size
    """
    pc = vllm_config.parallel_config
    cc = getattr(vllm_config, "cache_config", None)
    mc = getattr(vllm_config, "model_config", None)
    num_sched = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
    total_tokens = getattr(scheduler_output, "total_num_scheduled_tokens",
                           sum(num_sched.values()))

    # Build per-req seq_lens (num_computed_tokens + num_scheduled_tokens),
    # walking new + cached requests in the order the model runner would see
    # them. All values are CPU integers from scheduler bookkeeping — no
    # GPU work needed (see CommonAttentionMetadata docstring: "For many of
    # the tensors we keep both GPU and CPU versions.").
    atten_seqlens_q: list[int] = []
    atten_seqused_k: list[int] = []
    for r in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
        n_new = num_sched.get(r.req_id, 0)
        atten_seqlens_q.append(n_new)
        atten_seqused_k.append(r.num_computed_tokens + n_new)
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is not None:
        req_ids = getattr(cached, "req_ids", []) or []
        nct = getattr(cached, "num_computed_tokens", []) or []
        for i, rid in enumerate(req_ids):
            n_new = num_sched.get(rid, 0)
            atten_seqlens_q.append(n_new)
            atten_seqused_k.append(int(nct[i]) + n_new)

    # Per-req block count = ceil(seq_len / block_size); total = sum.
    block_size = getattr(cc, "block_size", 16) if cc else 16
    atten_req_blocks = [(sl + block_size - 1) // block_size
                        for sl in atten_seqused_k]
    atten_total_req_blocks = sum(atten_req_blocks)

    # block_table shape follows the model runner: rows = num_reqs,
    # cols = pre-allocated max blocks per req (= max_model_len / block_size),
    # NOT the batch-local max. Falls back to batch-local max if model_config
    # is missing.
    if mc is not None and getattr(mc, "max_model_len", None) is not None:
        max_blocks_per_req = mc.max_model_len // max(block_size, 1)
    else:
        max_blocks_per_req = max(atten_req_blocks) if atten_req_blocks else 0
    atten_block_table_shape = [len(atten_seqused_k), max_blocks_per_req]

    # KV-cache capacity: num_gpu_blocks is populated after the KVCacheManager
    # profile; may still be None if this view is computed pre-warmup.
    atten_total_kv_blocks = getattr(cc, "num_gpu_blocks", None) if cc else None

    # Truly global rank across DP × TP × PP world:
    #   global_rank = dp_rank * (tp_size * pp_size) + local_rank
    # (rank_coords["rank"] is the LOCAL rank inside one EngineCore process,
    #  0..(tp*pp - 1). Each DP engine runs in its own process, so multiple
    #  processes share the same local rank space — the DP offset lifts them
    #  into a single global index.)
    local_rank = rank_coords["rank"]
    tp_size = pc.tensor_parallel_size
    pp_size = pc.pipeline_parallel_size
    dp_rank = rank_coords["dp_rank"]
    global_rank = dp_rank * (tp_size * pp_size) + local_rank

    return {
        "step":                    getattr(patches, "CURRENT_STEP", 0),

        "num_reqs":                len(atten_seqlens_q),
        "total_tokens":            total_tokens,

        "atten_num_actual_tokens": total_tokens,
        "atten_seqlens_q":         atten_seqlens_q,
        "atten_seqused_k":         atten_seqused_k,
        "atten_block_table_shape": atten_block_table_shape,
        "atten_req_blocks":        atten_req_blocks,
        "atten_total_req_blocks":  atten_total_req_blocks,
        "atten_total_kv_blocks":   atten_total_kv_blocks,

        "global_rank":             global_rank,
        "pp_rank":                 rank_coords["pp_rank"],
        "pp_size":                 pp_size,
        "tp_rank":                 rank_coords["tp_rank"],
        "tp_size":                 tp_size,
        "dp_rank":                 dp_rank,
        "dp_size":                 pc.data_parallel_size,
    }


class InProcessExecutor(UniProcExecutor):
    """In-process multi-rank executor.

    Layout for one DP group: world_size = tp_size * pp_size workers.
    Each worker simulates one (tp_rank, pp_rank) pair. DP > 1 is handled
    by vLLM spawning separate EngineCore subprocesses upstream (and our
    forkserver-time patches apply to those too).
    """

    def _init_executor(self) -> None:
        pc = self.parallel_config
        tp = pc.tensor_parallel_size
        pp = pc.pipeline_parallel_size
        world_size = tp * pp

        distributed_init_method = get_distributed_init_method(get_ip(), get_open_port())
        shared_lock = Lock()

        # Build the full per-rank kwargs list once — each WorkerWrapperBase's
        # init_worker indexes into it via self.rpc_rank.
        all_kwargs = [
            dict(
                vllm_config=self.vllm_config,
                local_rank=rank,
                rank=rank,
                distributed_init_method=distributed_init_method,
                is_driver_worker=(rank == 0),
                shared_worker_lock=shared_lock,
            )
            for rank in range(world_size)
        ]

        self.workers: list[WorkerWrapperBase] = []
        for rank in range(world_size):
            w = WorkerWrapperBase(rpc_rank=rank)
            self._with_rank_context(rank, lambda w=w: w.init_worker(all_kwargs=all_kwargs))
            self._with_rank_context(rank, w.init_device)
            self._with_rank_context(rank, w.load_model)
            self.workers.append(w)

        # The driver_worker attribute is what UniProcExecutor's collective_rpc
        # reads — keep it pointing at rank 0 for any code paths we don't override.
        self.driver_worker = self.workers[0]

        # Mirror UniProcExecutor's async output thread (needed for non_block
        # path under async-sched).
        self.async_output_thread = None
        if self.max_concurrent_batches > 1:
            self.async_output_thread = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="WorkerAsyncOutput"
            )

        # vLLM platform hook (matches UniProcExecutor)
        from vllm.platforms import current_platform
        current_platform.update_block_size_for_backend(self.vllm_config)

    # -- rank context helper ------------------------------------------------

    def _rank_coords(self, rank: int) -> dict:
        pc = self.parallel_config
        tp = pc.tensor_parallel_size
        pp = pc.pipeline_parallel_size
        # Convention: rank = pp_rank * tp + tp_rank
        tp_rank = rank % tp
        pp_rank = rank // tp
        return dict(
            rank=rank,
            world_size=tp * pp,
            tp_rank=tp_rank, tp_world=tp,
            pp_rank=pp_rank, pp_world=pp,
            dp_rank=pc.data_parallel_rank, dp_world=pc.data_parallel_size,
            ep_rank=0, ep_world=1,  # EP layout requires model-specific handling
        )

    def _with_rank_context(self, rank: int, fn):
        set_rank_context(**self._rank_coords(rank))
        try:
            return fn()
        finally:
            # Reset to rank 0 between calls so other code seeing the global
            # context (during teardown / async output) gets a sensible default.
            set_rank_context(**self._rank_coords(0))

    # -- collective_rpc override --------------------------------------------

    def collective_rpc(  # type: ignore[override]
        self,
        method,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        single_value: bool = False,
    ) -> Any:
        if kwargs is None:
            kwargs = {}

        # Cross-rank visibility (Option B): for execute_model / sample_tokens
        # pre-compute every rank's view ONCE per step from the shared
        # scheduler_output, then expose to all mock invocations through
        # `patches.CURRENT_STEP_VIEWS`. Each rank's mock can read its own
        # view OR peer views without re-deriving from rank_coords.
        # Pre-compute per-rank views ONCE per step from the shared
        # scheduler_output, then call performance_estimation which writes
        # per-rank costs into patches.CURRENT_STEP_COSTS. Only execute_model
        # carries scheduler_output at args[0]; sample_tokens carries
        # grammar_output, so we don't trigger pre-compute there.
        if method == "execute_model" and args:
            scheduler_output = args[0]
            pc = self.vllm_config.parallel_config

            # ── Cross-DP barrier (Way 1, SharedMemory) ─────────────────
            # Every collective_rpc("execute_model", ...) call — busy or idle
            # — participates in the per-iteration rendezvous so DP counters
            # stay aligned. Peer DPs get a consistent world snapshot before
            # deciding whether to run a simulated step.
            iteration = dp_state.next_iter()
            my_summary = dp_state.summarize_scheduler_output(scheduler_output)
            world = dp_state.publish_and_await(
                pc.data_parallel_rank, pc.data_parallel_size,
                iteration, my_summary)
            world_total = sum(
                (w or {}).get("total_num_scheduled_tokens", 0)
                for w in world.values())

            # When the WHOLE DP world is idle: normally skip — no DP has
            # work this iteration. EXCEPT for DP>1 with a case-2 dummy
            # constant configured (SIM_DUMMY_STEP_TIME_US): the real
            # DP>1 server keeps running back-to-back dummy forwards
            # while every way is idle, so the simulator runs a
            # constant-time dummy step instead (see the dummy-step
            # section in performance_estimation). DP=1 always skips —
            # its real server never runs dummy forwards.
            _run_case2_dummy = (
                world_total == 0
                and pc.data_parallel_size > 1
                and _dummy_step_time_us() is not None)
            if world_total > 0 or _run_case2_dummy:
                patches.CURRENT_STEP = _next_step()
                patches.CURRENT_STEP_VIEWS = {
                    rank: compute_rank_view(
                        self._rank_coords(rank), scheduler_output, self.vllm_config)
                    for rank in range(len(self.workers))
                }
                # Stamp the cross-DP world token total onto every rank view
                # (already summed for the idle-skip check above). Downstream —
                # performance_estimation and the comm-op regressors
                # (all_gatherv_dispatch / reduce_scatterv_combine total_tokens) —
                # read it directly instead of re-summing across DPs.
                for _view in patches.CURRENT_STEP_VIEWS.values():
                    _view["world_total_tokens"] = world_total
                performance_estimation(
                    scheduler_output, patches.CURRENT_STEP_VIEWS,
                    world, self.vllm_config)
            else:
                # Fully idle world — clear any stale views, don't log or sleep.
                patches.CURRENT_STEP_VIEWS = None
        elif method != "sample_tokens":
            # Reset between non-fwd RPCs; leave intact across the
            # execute_model → sample_tokens pair within one step so the mock
            # sample_tokens can still read them.
            patches.CURRENT_STEP_VIEWS = None
            patches.CURRENT_STEP_COSTS = None

        per_rank_results: list[Any] = []
        for rank, w in enumerate(self.workers):
            set_rank_context(**self._rank_coords(rank))
            try:
                result = run_method(w, method, args, kwargs)
            finally:
                set_rank_context(**self._rank_coords(0))
            per_rank_results.append(result)

        # PP-bcast: for sample_tokens / execute_model with PP > 1, the
        # PP-last rank's sampled tokens need to reach every other PP rank's
        # input_batch.prev_sampled_token_ids before the next scheduler tick
        # (per §"Cross-rank metadata flow"). For our single-input-batch mock
        # this is a no-op; documented here as the hook point.
        # TODO: implement when adding real PP-bcast semantics.

        if single_value:
            # Per MultiprocExecutor._get_output_rank: PP-last + TP-0
            tp = self.parallel_config.tensor_parallel_size
            pp = self.parallel_config.pipeline_parallel_size
            output_rank = (pp - 1) * tp + 0
            result = per_rank_results[output_rank]
        else:
            result = per_rank_results

        if not non_block:
            return result

        # non_block path — mirror UniProcExecutor's Future wrapping +
        # AsyncModelRunnerOutput unwrapping.
        if isinstance(result, AsyncModelRunnerOutput):
            if self.async_output_thread is not None:
                if single_value:
                    return self.async_output_thread.submit(result.get_output)

                def _get_list():
                    return [result.get_output()]
                return self.async_output_thread.submit(_get_list)
            result = result.get_output()

        fut: concurrent.futures.Future = concurrent.futures.Future()
        try:
            fut.set_result(result)
        except Exception as e:
            fut.set_exception(e)
        return fut

    @classmethod
    def supports_async_scheduling(cls) -> bool:
        return True

    # Tell vLLM we support PP (passes the arg_utils.py:2010 supports_pp check).
    supports_pp = True
