"""Minimal simulator driver: PowerMoE-3b, DP=TP=PP=1, sync mode.

Drives EngineCore.step() directly (no AsyncLLM, no HTTP) until two dummy
requests with max_tokens=4 finish. Prints what Worker.execute_model sees
each step.
"""

from __future__ import annotations

import sys
import os

# Apply patches BEFORE importing anything from vllm
from simulator_v001 import patches  # noqa: F401
patches.apply_all(kv_cache_bytes=4 * 1024**3)

# Now safe to import vllm
from vllm import EngineArgs                                  # noqa: E402
from vllm.v1.engine.core import EngineCore                   # noqa: E402
from vllm.v1.executor.uniproc_executor import UniProcExecutor  # noqa: E402
from vllm.v1.request import Request                          # noqa: E402
from vllm.sampling_params import SamplingParams              # noqa: E402


MODEL = "ibm-research/PowerMoE-3b"


def build_engine_args() -> EngineArgs:
    return EngineArgs(
        model=MODEL,
        dtype="bfloat16",
        load_format="dummy",
        enforce_eager=True,             # skip CUDA-graph capture
        disable_log_stats=True,
        max_model_len=256,
        max_num_seqs=8,
        gpu_memory_utilization=0.1,
        # Single-rank for first PoC
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        distributed_executor_backend="uni",
    )


def make_request(req_id: str, prompt_len: int, max_tokens: int) -> Request:
    return Request(
        request_id=req_id,
        prompt_token_ids=list(range(prompt_len)),
        sampling_params=SamplingParams(max_tokens=max_tokens, ignore_eos=True),
        pooling_params=None,
        arrival_time=0.0,
    )


def main() -> None:
    args = build_engine_args()
    vllm_config = args.create_engine_config()
    print(f"[sim] VllmConfig built for {MODEL}", flush=True)

    engine = EngineCore(
        vllm_config=vllm_config,
        executor_class=UniProcExecutor,
        log_stats=False,
    )
    print(f"[sim] EngineCore constructed", flush=True)

    # Submit two dummy requests
    engine.add_request(make_request("req-0", prompt_len=8, max_tokens=4))
    engine.add_request(make_request("req-1", prompt_len=12, max_tokens=4))
    print(f"[sim] 2 requests added", flush=True)

    # Run the step loop until all requests finish or we exceed a budget
    BUDGET = 50
    # NOTE: We call engine.step_fn() (NOT engine.step()) — step_fn routes
    # to step_with_batch_queue when async_scheduling=True (matches what
    # EngineCoreProc.run_busy_loop does at core.py:1181). engine.step()
    # has its own inline execute_model→sample_tokens logic that bypasses
    # the async-sched path entirely.
    print(f"[sim] step_fn = {engine.step_fn.__name__} "
          f"(batch_queue_size={engine.batch_queue_size}, "
          f"async={engine.async_scheduling})", flush=True)
    for step_n in range(BUDGET):
        engine.step_fn()
        if (engine.scheduler.get_num_unfinished_requests() == 0
                and (engine.batch_queue is None or len(engine.batch_queue) == 0)):
            print(f"[sim] all requests finished after {step_n + 1} step_fn calls")
            break
    else:
        print(f"[sim] step budget ({BUDGET}) exhausted; "
              f"remaining: {engine.scheduler.get_num_unfinished_requests()}")

    print(f"\n[sim] captured {len(patches.RECORDS)} ForwardStepInfo records")
    for r in patches.RECORDS[:6]:
        print(f"  step={r.step} reqs={r.req_ids} tokens={r.total_num_scheduled_tokens} "
              f"finished={list(r.finished_req_ids)}")


if __name__ == "__main__":
    main()
