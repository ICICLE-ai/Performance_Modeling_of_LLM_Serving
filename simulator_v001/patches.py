"""Monkey-patches that disable real GPU/NCCL/compute while keeping the
vLLM forward loop running.

Per simulator_requirements.md:
  1. Disable the real forward computation (no kernels, no NCCL, no KV tensors)
  2. Keep the vLLM forward loop working (scheduler ticks, request lifecycle)
  3. Capture each rank's per-step forward information

Apply order (called by apply_all):
  1. torch.distributed stubs (must happen BEFORE any vllm import that
     hits torch.distributed at module load)
  2. Patch vLLM platform / Worker / GPUModelRunner methods
  3. Install the mock execute_model / sample_tokens
"""

from __future__ import annotations

import os
import time
import types
from typing import Any

# ---- Rank context ---------------------------------------------------------

# Updated by the simulator before each per-rank dispatch so distributed stubs
# return rank-appropriate values.
_RANK_CTX = {
    "rank": 0,
    "world_size": 1,
    "tp_rank": 0, "tp_world": 1,
    "pp_rank": 0, "pp_world": 1,
    "dp_rank": 0, "dp_world": 1,
    "ep_rank": 0, "ep_world": 1,
}


def set_rank_context(**kwargs) -> None:
    _RANK_CTX.update(kwargs)


def get_rank_context() -> dict:
    return dict(_RANK_CTX)


# ---- 1. torch.distributed stubs ------------------------------------------

def patch_torch_cuda() -> None:
    """Stub torch.cuda primitives that get called during vLLM init even
    when we never run real compute.
    """
    import torch

    # Streams / events
    class _StubStream:
        def __init__(self, *a, **kw): pass
        def synchronize(self): pass
        def wait_stream(self, s): pass
        def query(self): return True
        def __enter__(self): return self
        def __exit__(self, *exc): return False

    class _StubEvent:
        def __init__(self, *a, **kw): pass
        def record(self, *a, **kw): pass
        def wait(self, *a, **kw): pass
        def synchronize(self): pass
        def query(self): return True
        def elapsed_time(self, e): return 0.0

    torch.cuda.Stream = _StubStream
    torch.cuda.Event = _StubEvent

    # Memory + device queries
    def _no_op(*a, **kw): return None
    def _zero(*a, **kw): return 0
    def _mem_info(*a, **kw): return (1 << 34, 1 << 34)  # 16GB free / 16GB total
    torch.cuda.synchronize = _no_op
    torch.cuda.set_device = _no_op
    torch.cuda.empty_cache = _no_op
    torch.cuda.mem_get_info = _mem_info
    torch.cuda.memory_allocated = _zero
    torch.cuda.memory_reserved = _zero
    torch.cuda.max_memory_allocated = _zero
    torch.cuda.reset_peak_memory_stats = _no_op
    # Critical: vLLM uses torch.cuda.current_stream() in many places
    _stub_stream_instance = _StubStream()
    torch.cuda.current_stream = lambda device=None: _stub_stream_instance
    torch.cuda.default_stream = lambda device=None: _stub_stream_instance
    torch.cuda.stream = lambda s: _stub_stream_instance

    # torch.accelerator (newer torch) — vLLM 0.19 uses these
    if hasattr(torch, "accelerator"):
        torch.accelerator.set_device_index = _no_op
        torch.accelerator.empty_cache = _no_op
        torch.accelerator.device_count = lambda: 1


def patch_torch_distributed() -> None:
    """Stub the torch.distributed surface vLLM uses, BEFORE vllm imports."""
    import torch
    import torch.distributed as dist

    class _DummyGroup:
        def __init__(self, name: str = "dummy") -> None:
            self.name = name
        def size(self) -> int:
            return _RANK_CTX["world_size"]
        def rank(self) -> int:
            return _RANK_CTX["rank"]

    _DUMMY = _DummyGroup()

    def is_initialized(*a, **kw):
        return True

    def init_process_group(*a, **kw):
        return None

    def new_group(*a, **kw):
        return _DummyGroup("new")

    def get_rank(group=None):
        return _RANK_CTX["rank"]

    def get_world_size(group=None):
        return _RANK_CTX["world_size"]

    def barrier(*a, **kw):
        return None

    def _noop(*a, **kw):
        return None

    dist.is_initialized = is_initialized
    dist.init_process_group = init_process_group
    dist.new_group = new_group
    dist.get_rank = get_rank
    dist.get_world_size = get_world_size
    dist.barrier = barrier
    dist.destroy_process_group = _noop
    dist.is_available = lambda: True

    # Collective ops — no-op (return tensor unchanged for return-by-side-effect)
    for op in ("all_reduce", "broadcast", "all_gather", "all_gather_into_tensor",
               "reduce_scatter", "reduce_scatter_into_tensor",
               "reduce", "send", "recv", "isend", "irecv",
               "scatter", "gather", "all_to_all", "all_to_all_single"):
        setattr(dist, op, _noop)

    # ProcessGroup / Work stubs
    if not hasattr(dist, "GroupMember"):
        dist.GroupMember = types.SimpleNamespace(WORLD=_DUMMY)


# ---- 2. vLLM distributed parallel_state stubs -----------------------------

def patch_vllm_parallel_state() -> None:
    """Make get_tp_group / get_pp_group / get_dp_group etc. return stubs
    that read from the current rank context.
    """
    from vllm.distributed import parallel_state as ps

    class _StubCoord:
        def __init__(self, rank_key: str, world_key: str) -> None:
            self._rk, self._wk = rank_key, world_key
            self.cpu_group = None
            self.device_group = None

        @property
        def rank_in_group(self) -> int:
            return _RANK_CTX[self._rk]

        @property
        def world_size(self) -> int:
            return _RANK_CTX[self._wk]

        @property
        def is_first_rank(self) -> bool:
            return _RANK_CTX[self._rk] == 0

        @property
        def is_last_rank(self) -> bool:
            return _RANK_CTX[self._rk] == _RANK_CTX[self._wk] - 1

        # Common methods called on group coordinators
        def all_reduce(self, x):
            return x

        def all_gather(self, x, dim=0):
            return x

        def broadcast(self, x, src=0):
            return x

        def barrier(self):
            return None

        def send(self, x, dst):
            return None

        def recv(self, shape, dtype, src):
            import torch
            return torch.zeros(shape, dtype=dtype)

    tp_stub = _StubCoord("tp_rank", "tp_world")
    pp_stub = _StubCoord("pp_rank", "pp_world")
    dp_stub = _StubCoord("dp_rank", "dp_world")
    ep_stub = _StubCoord("ep_rank", "ep_world")

    ps.get_tp_group = lambda: tp_stub
    ps.get_pp_group = lambda: pp_stub
    ps.get_dp_group = lambda: dp_stub
    if hasattr(ps, "get_ep_group"):
        ps.get_ep_group = lambda: ep_stub

    ps.get_tensor_model_parallel_world_size = lambda: _RANK_CTX["tp_world"]
    ps.get_tensor_model_parallel_rank = lambda: _RANK_CTX["tp_rank"]
    ps.get_pipeline_model_parallel_world_size = lambda: _RANK_CTX["pp_world"]
    ps.get_pipeline_model_parallel_rank = lambda: _RANK_CTX["pp_rank"]

    if hasattr(ps, "init_distributed_environment"):
        ps.init_distributed_environment = lambda *a, **kw: None
    if hasattr(ps, "initialize_model_parallel"):
        ps.initialize_model_parallel = lambda *a, **kw: None
    if hasattr(ps, "ensure_model_parallel_initialized"):
        ps.ensure_model_parallel_initialized = lambda *a, **kw: None


# ---- 3. Worker patches ----------------------------------------------------

# Step counter per (rank), printed when execute_model fires
_STEP_COUNT: dict[int, int] = {}
# Captured ForwardStepInfo records (in-memory log per §3.2 option)
RECORDS: list = []

# Populated by InProcessExecutor.collective_rpc once per execute_model /
# sample_tokens step — maps rank -> view dict (see compute_rank_view in
# simulator.inprocess_executor). Each rank's mock_execute_model can read
# its own view AND peer views from this without re-deriving.
CURRENT_STEP_VIEWS: dict[int, dict] | None = None

# Populated by InProcessExecutor.collective_rpc once per step via
# performance_estimation() — maps rank -> cost dict (e.g.
# {'fwd_time_us': ..., 'fwd_energy_uj': ...}). None until the cost-model
# accumulator is implemented.
CURRENT_STEP_COSTS: dict[int, dict] | None = None


def patch_worker(kv_cache_bytes: int = 4 * 1024**3) -> None:
    """Patch v1 Worker + GPUModelRunner so init runs without GPU/NCCL/weights
    and execute_model/sample_tokens produce mock output.
    """
    from vllm.v1.worker import gpu_worker as gw
    from vllm.v1.worker import gpu_model_runner as gmr

    # --- init_device: skip CUDA setup, just store a CPU device handle ---
    def init_device(self):
        import torch
        self.device = torch.device("cpu")
        # Some downstream code reads self.init_snapshot / self.requested_memory
        self.init_snapshot = types.SimpleNamespace(free_memory=0, total_memory=0)
        self.requested_memory = kv_cache_bytes
        # Build the model_runner now — vLLM normally does this in load_model
        if not hasattr(self, "model_runner") or self.model_runner is None:
            self.model_runner = gmr.GPUModelRunner(self.vllm_config, self.device)

    gw.Worker.init_device = init_device

    # --- load_model: no real loading; stub model object ---
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        import torch.nn as nn
        # Provide a minimal stub model the model_runner can attach
        class _StubModel(nn.Module):
            def forward(self, *a, **kw):
                raise RuntimeError("simulator: stub model.forward called")
        self.model_runner.model = _StubModel()

    gw.Worker.load_model = load_model

    # --- determine_available_memory: hand back configured budget ---
    gw.Worker.determine_available_memory = lambda self: kv_cache_bytes

    # --- compile_or_warm_up_model: no-op ---
    gw.Worker.compile_or_warm_up_model = lambda self: 0.0

    # --- execute_dummy_batch: DP-sync idle tick; no compute needed ---
    # Without this stub, DP > 1 hits an AttributeError because the default
    # impl calls model_runner._dummy_run which touches distributed group state
    # we haven't fully stubbed.
    gw.Worker.execute_dummy_batch = lambda self: None

    # --- initialize_from_config: skip KV allocation; record only metadata ---
    def initialize_from_config(self, kv_cache_config) -> None:
        self.kv_cache_config = kv_cache_config

    gw.Worker.initialize_from_config = initialize_from_config

    # --- GPUModelRunner: skip profile_run + KV alloc ---
    gmr.GPUModelRunner.profile_run = lambda self: None
    if hasattr(gmr.GPUModelRunner, "initialize_kv_cache_tensors"):
        gmr.GPUModelRunner.initialize_kv_cache_tensors = lambda self, *a, **kw: None
    if hasattr(gmr.GPUModelRunner, "initialize_kv_cache"):
        orig_init_kv = gmr.GPUModelRunner.initialize_kv_cache
        def initialize_kv_cache(self, kv_cache_config) -> None:
            # Only stash the config; no tensors
            self.kv_cache_config = kv_cache_config
        gmr.GPUModelRunner.initialize_kv_cache = initialize_kv_cache

    # --- Mock execute_model + sample_tokens (two-stage, async-sched compatible) ---
    # Pattern per §2.8:
    #   execute_model: stash state, return None
    #   sample_tokens: read state, build ModelRunnerOutput, clear state, return it
    # Works for both:
    #   - EngineCore.step() — calls execute_model; if it returns None, calls
    #     sample_tokens (core.py:399 area).
    #   - EngineCore.step_with_batch_queue() — calls execute_model then
    #     sample_tokens unconditionally for model_executed batches.

    # The mock must return a sampled token for EXACTLY the steps where the
    # scheduler added an output placeholder, i.e. where the step is NOT an
    # `is_prefill_chunk` (scheduler.py:989-992, evaluated AFTER advancing
    # num_computed_tokens by this step's scheduled count):
    #
    #     is_prefill_chunk = computed_after < num_tokens + num_output_placeholders
    #                      = computed_after < prompt_len + (O + PH)
    #
    # Both mismatched directions break the engine silently:
    #   - [] on a placeholder step (e.g. the prompt-completing prefill)
    #     leaks a placeholder forever → the async skip-branch
    #     (scheduler.py:395, `C + 2 - PH >= prompt + max_tokens`) fires one
    #     step early → the LAST token is never scheduled → check_stop never
    #     reaches max_tokens → no finish_reason → client hangs forever.
    #   - [42] on a prefill-chunk step (e.g. re-prefill after preemption,
    #     where C < prompt + O) over-decrements placeholders → the
    #     `assert num_output_placeholders >= 0` crash we hit on long-prompt
    #     runs with KV-pressure preemptions.
    #
    # All the terms are available in scheduler_output (no-spec case):
    #   new req:    O = PH = 0, prompt_len = len(prompt_token_ids),
    #               computed_after = num_computed_tokens + n_new
    #   cached req: CachedRequestData.num_output_tokens[i] is populated by
    #               vLLM as (num_output_tokens + num_output_placeholders) —
    #               exactly the (O + PH) term; num_computed_tokens[i] is the
    #               pre-advance count.
    # _PROMPT_LEN caches prompt lengths so cached-req steps can look them up.
    _PROMPT_LEN: dict[str, int] = {}

    def _produces_token(scheduler_output, req_id, n_new) -> bool:
        """True iff the scheduler added an output placeholder for req_id this
        step — mirrors is_prefill_chunk exactly (see comment above)."""
        # NEW request in this step: cache prompt_len; O = PH = 0.
        for r in getattr(scheduler_output, "scheduled_new_reqs", None) or []:
            if r.req_id == req_id:
                prompt_len = len(r.prompt_token_ids)
                _PROMPT_LEN[req_id] = prompt_len
                return r.num_computed_tokens + n_new >= prompt_len
        # CACHED request: num_output_tokens[i] already includes placeholders.
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        prompt_len = _PROMPT_LEN.get(req_id)
        if cached is not None and prompt_len is not None:
            req_ids_c = getattr(cached, "req_ids", []) or []
            if req_id in req_ids_c:
                i = req_ids_c.index(req_id)
                computed_after = int(
                    (getattr(cached, "num_computed_tokens", []) or [0])[i]) + n_new
                out_plus_ph = int(
                    (getattr(cached, "num_output_tokens", []) or [0])[i])
                return computed_after >= prompt_len + out_plus_ph
        # No info to decide → assume decode (safe for typical decode-only batches).
        return True

    _MOCK_DBG_COUNTER = [0]

    def _build_modelrunner_output(scheduler_output):
        from vllm.v1.outputs import ModelRunnerOutput
        num_sched = getattr(scheduler_output, "num_scheduled_tokens", {}) or {}
        req_ids = list(num_sched.keys())
        # One sampled token per req in decode; empty list per req still in prefill.
        sampled = [
            [42] if _produces_token(scheduler_output, rid, num_sched[rid]) else []
            for rid in req_ids
        ]

        # DEBUG: log the mock's return every ~50 non-empty batches so we can
        # see if [42] tokens are actually being produced. If sampled is
        # [[42], [42], …], the mock is working; if it's [[], [], …], the
        # _produces_token guard is misfiring for decode steps.
        if req_ids:
            _MOCK_DBG_COUNTER[0] += 1
            if _MOCK_DBG_COUNTER[0] % 50 == 1:
                new_reqs_here = [r.req_id for r in
                    getattr(scheduler_output, "scheduled_new_reqs", None) or []]
                cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
                cached_ids = list(getattr(cached, "req_ids", []) or []) if cached else []
                print(f"[mock_out] rank={_RANK_CTX['rank']} "
                      f"n_reqs={len(req_ids)} "
                      f"sampled={sampled} "
                      f"num_sched_tokens={num_sched} "
                      f"new_reqs={new_reqs_here} cached_reqs={cached_ids} "
                      f"prompt_len_cache_size={len(_PROMPT_LEN)}",
                      flush=True)

        # Clean up state for reqs the scheduler tells us are finished.
        finished = getattr(scheduler_output, "finished_req_ids", None) or ()
        if finished:
            print(f"[mock_out] rank={_RANK_CTX['rank']} "
                  f"cleaning finished={list(finished)}", flush=True)
        for fid in finished:
            _PROMPT_LEN.pop(fid, None)
        return ModelRunnerOutput(
            req_ids=req_ids,
            req_id_to_index={r: i for i, r in enumerate(req_ids)},
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        )

    def _capture(scheduler_output, suffix=""):
        from simulator_v001.forward_step_info import ForwardStepInfo
        rank = _RANK_CTX["rank"]
        _STEP_COUNT[rank] = _STEP_COUNT.get(rank, 0) + 1
        step = _STEP_COUNT[rank]
        num_sched = dict(getattr(scheduler_output, "num_scheduled_tokens", {}))
        req_ids = list(num_sched.keys())
        finished = set(getattr(scheduler_output, "finished_req_ids", set()) or set())

        # Cross-rank views computed once per step by the executor (Option B).
        views = CURRENT_STEP_VIEWS
        my_view = views.get(rank) if views else None
        peer_views = ({r: v for r, v in views.items() if r != rank}
                      if views else None)

        info = ForwardStepInfo(
            rank_id=rank,
            dp_rank=_RANK_CTX["dp_rank"], tp_rank=_RANK_CTX["tp_rank"],
            pp_rank=_RANK_CTX["pp_rank"], ep_rank=_RANK_CTX["ep_rank"],
            step=step,
            timestamp_ns=time.time_ns(),
            num_reqs=len(req_ids),
            num_scheduled_tokens=num_sched,
            total_num_scheduled_tokens=sum(num_sched.values()),
            prefill_req_ids=[],
            decode_req_ids=[],
            req_ids=req_ids,
            finished_req_ids=finished,
            my_view=my_view,
            peer_views=peer_views,
        )
        RECORDS.append(info)
        peers_str = (f" peers={sorted(peer_views.keys())}"
                     if peer_views else "")
        print(f"[sim] step={step} rank={rank} num_reqs={info.num_reqs} "
              f"tokens={info.total_num_scheduled_tokens} "
              f"finished={list(finished)}{peers_str}{suffix}", flush=True)

    def mock_execute_model(self, scheduler_output):
        # Capture the per-step record HERE — execute_model is where the forward
        # info is naturally available (per §3.1).
        _capture(scheduler_output)

        # If the batch has no scheduled tokens, the engine takes the
        # `not model_executed` path in step_with_batch_queue (core.py:457) which
        # uses exec_future directly — so return a fully-formed empty
        # ModelRunnerOutput, NOT None. (Returning None there triggers
        # `core.py:504 RuntimeError("unexpected error")`.)
        if scheduler_output.total_num_scheduled_tokens == 0:
            return _build_modelrunner_output(scheduler_output)

        # Otherwise, normal two-stage path: stash state, return None to signal
        # "intermediate result waiting for sample_tokens".
        self.model_runner._sim_pending_so = scheduler_output
        return None

    def mock_sample_tokens(self, grammar_output=None):
        so = getattr(self.model_runner, "_sim_pending_so", None)
        if so is None:
            raise RuntimeError("simulator: sample_tokens called without prior "
                               "execute_model — protocol violation")
        out = _build_modelrunner_output(so)
        self.model_runner._sim_pending_so = None
        return out

    gw.Worker.execute_model = mock_execute_model
    gw.Worker.sample_tokens = mock_sample_tokens

    # --- get_supported_tasks ---
    # Default impl walks model.get_model() to detect generate/pooling/etc.
    # — our stub model isn't recognized. Hardcode based on runner_type so the
    # API server registers /v1/completions etc. correctly.
    def get_supported_tasks(self):
        runner_type = self.vllm_config.model_config.runner_type
        if runner_type == "generate":
            return ("generate",)
        if runner_type == "pooling":
            return ()  # no real pooler; skip pooling routes
        return ()
    gw.Worker.get_supported_tasks = get_supported_tasks
    gmr.GPUModelRunner.get_supported_tasks = lambda self: get_supported_tasks(
        types.SimpleNamespace(vllm_config=self.vllm_config))

    # Safety stubs at the GPUModelRunner level — Worker.execute_model normally
    # delegates here, but our Worker mock takes over completely.
    def _gmr_unreachable(*a, **kw):
        raise RuntimeError("simulator: GPUModelRunner.{execute_model,sample_tokens} "
                           "called directly — Worker patches should intercept first")
    gmr.GPUModelRunner.execute_model = _gmr_unreachable
    gmr.GPUModelRunner.sample_tokens = _gmr_unreachable


# ---- 4. Platform stub (claim CUDA so DeviceConfig accepts the path) -------

def patch_platform() -> None:
    """Force vLLM to think we're on CUDA so DeviceConfig validates. Our other
    patches catch the actual GPU calls so no real CUDA work happens.
    """
    from vllm import platforms

    # Make current_platform a CudaPlatform-ish stub. The simplest path: import
    # CudaPlatform (the class itself doesn't initialize CUDA) and force
    # device_type='cuda' / is_cuda()==True at the module level.
    from vllm.platforms.cuda import CudaPlatformBase

    class _SimPlatform(CudaPlatformBase):
        device_type = "cuda"
        dispatch_key = "CUDA"
        ray_device_key = "GPU"
        device_control_env_var = "CUDA_VISIBLE_DEVICES"
        dist_backend = "nccl"

        @classmethod
        def is_cuda(cls) -> bool:
            return True

        @classmethod
        def is_async_output_supported(cls, enforce_eager) -> bool:
            return False

        @classmethod
        def get_device_capability(cls, device_id: int = 0):
            return None  # no specific capability

        @classmethod
        def check_if_supports_dtype(cls, dtype) -> None:
            return None  # accept any dtype

        @classmethod
        def inference_mode(cls):
            import contextlib
            return contextlib.nullcontext()

        @classmethod
        def is_pin_memory_available(cls) -> bool:
            return False  # no real GPU → no pinning

        @classmethod
        def num_compute_units(cls, device_id: int = 0) -> int:
            return 1

        @classmethod
        def get_attn_backend_cls(cls, *a, **kw):
            return None  # no real attention

    sim_platform = _SimPlatform()
    # Override the module __getattr__ resolution
    import vllm.platforms as _pl
    _pl._current_platform = sim_platform
    _pl.current_platform = sim_platform
    # Override resolver functions
    _pl.resolve_current_platform_cls_qualname = lambda: f"{_SimPlatform.__module__}.{_SimPlatform.__name__}"


# ---- 5. Engine-level patches (synthesize KVCacheConfig) ------------------

def patch_engine_core(num_blocks: int = 256) -> None:
    """Bypass model-architecture-walking KV-cache spec inference. Build a
    one-group FullAttentionSpec from model_config — per §1.2 'KV cache size
    is set manually from the simulator config'.
    """
    from vllm.v1.engine import core as core_mod
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, KVCacheTensor,
    )
    import torch

    def _initialize_kv_caches(self, vllm_config):
        model_cfg = vllm_config.model_config
        cache_cfg = vllm_config.cache_config
        block_size = cache_cfg.block_size or 16

        num_layers = model_cfg.hf_config.num_hidden_layers
        num_kv_heads = (
            getattr(model_cfg.hf_config, "num_key_value_heads", None)
            or model_cfg.hf_config.num_attention_heads
        )
        head_size = (
            getattr(model_cfg.hf_config, "head_dim", None)
            or model_cfg.hf_config.hidden_size // model_cfg.hf_config.num_attention_heads
        )

        layer_names = [f"layers.{i}.self_attn" for i in range(num_layers)]
        spec = FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=num_kv_heads,
            head_size=head_size,
            dtype=torch.bfloat16,
        )
        tensors = [KVCacheTensor(size=1, shared_by=[name]) for name in layer_names]
        group = KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)

        # Set num_blocks on cache_config so other code paths see it
        cache_cfg.num_gpu_blocks = num_blocks

        # Tell the executor to "initialize" the (mock) KV cache. The
        # executor's initialize_from_config indexes by global_rank, so the
        # list must have one entry per worker (all the same config — we
        # synthesize once and replicate).
        kv_cache_config = KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=tensors,
            kv_cache_groups=[group],
        )
        world_size = (vllm_config.parallel_config.tensor_parallel_size
                      * vllm_config.parallel_config.pipeline_parallel_size)
        self.model_executor.initialize_from_config([kv_cache_config] * world_size)
        return kv_cache_config

    core_mod.EngineCore._initialize_kv_caches = _initialize_kv_caches


# ---- 6. Apply-all entry point --------------------------------------------

def patch_arg_utils() -> None:
    """Relax EngineArgs._check_feature_supported so PP > 1 works with our
    class-path executor (arg_utils.py:2010 hard-codes ray/mp/external_launcher
    via getattr on the string).
    """
    from vllm.engine import arg_utils as au

    orig = au.EngineArgs._check_feature_supported

    def patched(self):
        backend = self.distributed_executor_backend
        if isinstance(backend, str) and "." in backend:
            # Class-path backend (e.g. "simulator_v001.inprocess_executor.InProcessExecutor")
            # — temporarily masquerade as external_launcher to pass the PP check.
            self.distributed_executor_backend = "external_launcher"
            try:
                return orig(self)
            finally:
                self.distributed_executor_backend = backend
        return orig(self)

    au.EngineArgs._check_feature_supported = patched


def estimate_kv_cache_bytes(model: str, num_blocks: int,
                            block_size: int = 16, dtype_size: int = 2) -> int:
    """Compute the KV-cache byte budget that corresponds to `num_blocks`
    blocks of the given model.

    bytes_per_block = 2 (K + V)
                    × block_size
                    × num_kv_heads
                    × head_dim
                    × dtype_size
                    × num_hidden_layers

    Used so that `Worker.determine_available_memory()` returns a value
    consistent with the actual `num_blocks` the scheduler was told to
    use (single source of truth: `num_blocks`).
    """
    # Lazy: this is the only place we depend on `transformers` directly,
    # and it must run BEFORE vllm imports (so apply_all can use the result).
    from transformers import AutoConfig
    hf = AutoConfig.from_pretrained(model)
    num_kv_heads = (getattr(hf, "num_key_value_heads", None)
                    or hf.num_attention_heads)
    head_dim = (getattr(hf, "head_dim", None)
                or hf.hidden_size // hf.num_attention_heads)
    num_layers = hf.num_hidden_layers
    bytes_per_block = (2 * block_size * num_kv_heads * head_dim
                       * dtype_size * num_layers)
    return num_blocks * bytes_per_block


def patch_output_path_tracing() -> None:
    """DEBUG: trace the engine→client output-delivery chain at its three
    links so a hang can be localized from the logs alone:

      [trace-eng] update_from_output   — scheduler produced EngineCoreOutputs
      [trace-eng] output-socket thread — send thread started / dequeued+sent
      [trace-api] process_outputs      — APIServer received them

    All three are runtime monkey-patches on vLLM classes (no conda files
    touched). Remove this call from apply_all once the response-delivery
    bug is fixed.
    """
    # ── Link 1: scheduler → EngineCoreOutputs production (engine proc) ──
    from vllm.v1.core.sched.scheduler import Scheduler

    _orig_ufo = Scheduler.update_from_output

    def traced_update_from_output(self, scheduler_output, model_runner_output):
        ret = _orig_ufo(self, scheduler_output, model_runner_output)
        try:
            for client_idx, eco in (ret or {}).items():
                outs = getattr(eco, "outputs", []) or []
                if not outs:
                    continue
                fins = [
                    f"{o.request_id}:{o.finish_reason}"
                    for o in outs
                    if o.finish_reason is not None
                ]
                # Log every batch that carries a finish; sample the rest.
                _TRACE_UFO_N[0] += 1
                if fins or _TRACE_UFO_N[0] % 100 == 1:
                    print(
                        f"[trace-eng] update_from_output → client={client_idx} "
                        f"n_outputs={len(outs)} finished={fins}",
                        flush=True,
                    )
        except Exception as e:
            print(f"[trace-eng] update_from_output introspect error: {e}",
                  flush=True)
        return ret

    _TRACE_UFO_N = [0]
    Scheduler.update_from_output = traced_update_from_output

    # ── Link 2: output queue → ZMQ send thread (engine proc) ────────────
    from vllm.v1.engine.core import EngineCoreProc

    _orig_pos = EngineCoreProc.process_output_sockets

    def traced_process_output_sockets(self, output_paths, coord_output_path,
                                      engine_index):
        print(f"[trace-eng] output-socket thread START engine={engine_index} "
              f"paths={output_paths} coord={coord_output_path}", flush=True)
        orig_get = self.output_queue.get
        counter = [0]

        def logging_get(*a, **k):
            item = orig_get(*a, **k)
            try:
                if isinstance(item, tuple):
                    ci, eco = item
                    outs = getattr(eco, "outputs", []) or []
                    fins = [o.request_id for o in outs
                            if o.finish_reason is not None]
                    counter[0] += 1
                    if fins or counter[0] % 100 == 1:
                        print(f"[trace-eng] SEND → client={ci} "
                              f"n_outputs={len(outs)} finished={fins}",
                              flush=True)
            except Exception:
                pass
            return item

        self.output_queue.get = logging_get
        return _orig_pos(self, output_paths, coord_output_path, engine_index)

    EngineCoreProc.process_output_sockets = traced_process_output_sockets

    # ── Link 3: APIServer receive (API proc) ────────────────────────────
    from vllm.v1.engine.output_processor import OutputProcessor

    _orig_po = OutputProcessor.process_outputs
    _TRACE_PO_N = [0]

    def traced_process_outputs(self, engine_core_outputs, *a, **k):
        try:
            outs = engine_core_outputs or []
            fins = [o.request_id for o in outs if o.finish_reason is not None]
            _TRACE_PO_N[0] += 1
            if fins or _TRACE_PO_N[0] % 100 == 1:
                print(f"[trace-api] process_outputs ← n={len(outs)} "
                      f"finished={fins}", flush=True)
        except Exception:
            pass
        return _orig_po(self, engine_core_outputs, *a, **k)

    OutputProcessor.process_outputs = traced_process_outputs

    # ── Link 0: the finish decision itself (engine proc) ────────────────
    # check_stop is called from Scheduler._update_request_with_output; it
    # decides FINISHED_LENGTH_CAPPED. scheduler.py imports it by name, so
    # patch the reference INSIDE the scheduler module namespace.
    import vllm.v1.core.sched.scheduler as _sched_mod

    _orig_check_stop = _sched_mod.check_stop

    def traced_check_stop(request, max_model_len):
        res = _orig_check_stop(request, max_model_len)
        try:
            mt = request.max_tokens
            if res or request.num_output_tokens >= mt - 2:
                print(f"[trace-eng] check_stop req={request.request_id} "
                      f"O={request.num_output_tokens}/{mt} "
                      f"T={request.num_tokens} "
                      f"PH={request.num_output_placeholders} "
                      f"→ stopped={res} status={request.status}", flush=True)
        except Exception:
            pass
        return res

    _sched_mod.check_stop = traced_check_stop

    # Trace near-final per-request updates: what tokens arrived, what came
    # back, and the placeholder state — the exact spot where a finish can
    # get swallowed under async scheduling.
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler

    _orig_uro = AsyncScheduler._update_request_with_output

    def traced_update_request(self, request, new_token_ids):
        out = _orig_uro(self, request, new_token_ids)
        try:
            mt = request.max_tokens
            if request.num_output_tokens >= mt - 3:
                print(f"[trace-eng] _update_request_with_output "
                      f"req={request.request_id} in={new_token_ids} "
                      f"→ ret={out[0]} stopped={out[1]} "
                      f"O={request.num_output_tokens}/{mt} "
                      f"PH={request.num_output_placeholders} "
                      f"discard={getattr(request, 'discard_latest_async_tokens', '?')}",
                      flush=True)
        except Exception:
            pass
        return out

    AsyncScheduler._update_request_with_output = traced_update_request

    # Catch EVERY removal path (finish, abort, disconnect) — _free_request
    # is the single funnel through which requests leave the scheduler.
    _orig_free = _sched_mod.Scheduler._free_request

    def traced_free_request(self, request, *a, **k):
        print(f"[trace-eng] _free_request req={request.request_id} "
              f"status={request.status} O={request.num_output_tokens}",
              flush=True)
        return _orig_free(self, request, *a, **k)

    _sched_mod.Scheduler._free_request = traced_free_request


def apply_all(kv_cache_bytes: int = 4 * 1024**3, num_blocks: int = 256) -> None:
    patch_torch_cuda()
    patch_torch_distributed()
    patch_platform()
    # vllm import must come AFTER torch.distributed stubs so module-level
    # accesses see the stubs.
    patch_vllm_parallel_state()
    patch_worker(kv_cache_bytes=kv_cache_bytes)
    patch_engine_core(num_blocks=num_blocks)
    patch_arg_utils()
    patch_output_path_tracing()
