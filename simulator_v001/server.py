"""Simulator HTTP server — OpenAI-compatible endpoints backed by mocked vLLM.

Per simulator_requirements.md §2.1:
  Stand up an HTTP server exposing the same OpenAI-compatible endpoints
  (/v1/completions, /v1/chat/completions) as vllm serve. Reuse
  vllm.entrypoints.openai.api_server and the AsyncLLM engine class —
  only patch the GPU-touching boundaries.

Usage:
  python -m simulator_v001.server --port 8765 --model ibm-research/PowerMoE-3b \
    --tp 2 --pp 1 --dp 1 --num-blocks 512

Stops on SIGINT/SIGTERM.
"""

from __future__ import annotations

import os

# Single-thread the math libs BEFORE anything imports numpy / sklearn / xgboost.
# The cost-model regressors are tiny per-op predicts; OpenMP/BLAS thread pools
# add ~30x overhead per call. This MUST run before the first numpy import
# (OpenMP reads OMP_NUM_THREADS when libgomp loads) — setting it later (e.g.
# inside regressor_tools, after transformers already imported numpy) is a
# no-op. Cuts a per-step cost prediction from ~3.6 s to ~0.5 s.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import asyncio
import sys

# GIL switch interval: default 5 ms means a compute-holding thread keeps
# the GIL up to 5 ms while a predict-pool worker's short glue section
# waits — measured as ~6.5 ms of per-step "wait" for ~1.6 ms of actual
# predict work inside the engine loop. 0.5 ms makes handoffs frequent
# enough for the ~0.2 ms tasks; inherited by forked EngineCore children.
sys.setswitchinterval(0.0005)

# EngineCore process placement. Default: in-process (=0), the historically
# validated mode. SIM_ENGINE_MULTIPROC=1 lets vLLM put EngineCore in its own
# subprocess: vLLM 0.19 starts it with the FORK context
# (VLLM_WORKER_MULTIPROC_METHOD default "fork", see vllm/utils/system_utils
# get_mp_context — the old "forkserver re-imports vllm" concern no longer
# holds), so the monkey-patches and preloaded regressors applied below,
# BEFORE run_server(), are inherited by the child. The win: the cost model
# stops sharing the GIL with the API server's HTTP/output handling —
# in-process it measured ~8 ms/step for work that costs ~3 ms alone.
if os.environ.get("SIM_ENGINE_MULTIPROC") == "1":
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1"
else:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--model", type=str, default="ibm-research/PowerMoE-3b")
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="Cap total sequence length (prompt + generation). "
                             "Must be <= model.config.max_position_embeddings. "
                             "Default: unset, so vLLM falls back to the HF "
                             "config's ceiling for the chosen model.")
    parser.add_argument("--hf-overrides", type=str, default=None,
                        help="JSON dict forwarded to vLLM's --hf-overrides "
                             "(e.g. the serving script's rope_scaling "
                             "override that extends the context window). "
                             "Default: no override.")
    parser.add_argument("--tp", type=int, default=1, help="tensor-parallel size")
    parser.add_argument("--pp", type=int, default=1, help="pipeline-parallel size")
    parser.add_argument("--dp", type=int, default=1, help="data-parallel size")
    parser.add_argument("--ep", action="store_true", help="enable expert parallelism")
    parser.add_argument("--num-blocks", type=int, default=256,
                        help="KV cache block count (the single capacity knob — "
                             "kv_cache_bytes is derived from this via the HF config)")
    parser.add_argument("--max-num-seqs", type=int, default=16,
                        help="Max concurrent sequences in a batch "
                             "(vLLM --max-num-seqs).")
    parser.add_argument("--max-num-batched-tokens", type=int, default=None,
                        help="Max tokens per scheduler tick (vLLM "
                             "--max-num-batched-tokens). Default: vLLM's own default.")
    parser.add_argument("--no-enforce-eager", action="store_true",
                        help="Disable --enforce-eager (default: enforced, since "
                             "the simulator mocks CUDA kernels — only turn off if "
                             "you know why).")
    parser.add_argument("--prefix-caching", action="store_true",
                        help="Enable vLLM prefix caching. Default: disabled "
                             "(matches the profiling scripts' "
                             "--no-prefix-caching for reproducible per-step "
                             "KV-block accounting).")
    parser.add_argument("--sim-output-dir", type=str, default=None,
                        help="Directory for per-rank view CSVs written by the "
                             "performance-estimation hook. Default: "
                             "simulator/simulator_output next to the code.")

    # ── Cost-model inputs (regressor_tools) ──
    parser.add_argument("--cluster-model", type=str, default=None,
                        help="cluster_model.joblib from a tuning run's "
                             "cluster/ folder — enables PER-CLUSTER "
                             "regressors (each step is KMeans-assigned "
                             "to its fwd-config cluster)")
    parser.add_argument("--regressors-map", type=str, default=None,
                        help="regressors_map.yml from a tuning run "
                             "folder: {cluster_N: regressor folder}; "
                             "used with --cluster-model. Clusters "
                             "missing from the map fall back to "
                             "--regressor-folder")
    parser.add_argument("--cluster-calibration", type=str, default=None,
                        help="CLUSTER-LEVEL step-total calibration: a "
                             "tuning run's cluster/summary.csv (per-"
                             "cluster replay-vs-real time/energy errors)"
                             " — predicted step totals are rescaled from"
                             " replay scale to real-server scale with "
                             "the step's own cluster's factors. Needs "
                             "--cluster-model/--regressors-map")
    parser.add_argument("--calibration-cluster-model", type=str,
                        default=None,
                        help="CALIBRATION-ONLY cluster model "
                             "(build_calibration_clusters.py output): "
                             "the per-cluster calibration factors are "
                             "keyed by THIS KMeans (any cluster count) "
                             "while --cluster-model keeps selecting the "
                             "per-cluster regressors. "
                             "--cluster-calibration must point at the "
                             "matching calibration_summary_k<k>.csv.")
    parser.add_argument("--step-error-regressors", type=str, default=None,
                        help="PER-SHAPE step-total calibration: an "
                             "additional_regressors training output "
                             "regressors/ folder (step_errors_busy + "
                             "inter_step_power models). Overrides the "
                             "per-cluster --cluster-calibration "
                             "constants: each step's replay->real "
                             "correction is predicted from its own "
                             "shape and pre-step power state (idle "
                             "power before the first step, the "
                             "inter_step_power model afterwards).")
    parser.add_argument("--regressor-folder", type=str, default=None,
                        help="Trained-regressor folder for the served model, "
                             "e.g. simulator/sampling_data/ascend/Mixtral-8x7B/"
                             "regressors (holds tunning_summary.csv + the "
                             "per-operator .joblib artifacts). Default: derived "
                             "from the model + cluster under sampling_data/.")
    parser.add_argument("--shape-compute-folder", type=str, default=None,
                        help="Folder of per-model computation shape-compute "
                             "modules (one <short>.py per model), e.g. "
                             "simulator/regressor_input_shape_compute/"
                             "computation.")
    parser.add_argument("--operator-config", type=str, default=None,
                        help="Per-operator x/y regressor column YAML, e.g. "
                             "simulator/operator_regressor_configs/"
                             "infer_columns_config.yml.")
    parser.add_argument("--archi-config", type=str, default=None,
                        help="Per-model operator-order YAML, e.g. "
                             "simulator/architecture_config/"
                             "model_archi_configs.yml.")
    parser.add_argument("--fixed-cost-config", type=str, default=None,
                        help="YAML of hard-coded costs for operators with no "
                             "trained regressor (too few samples, e.g. "
                             "dp_coordinate_batch), keyed model -> op -> "
                             "target: value. One file per cluster; e.g. "
                             "simulator/operator_regressor_configs/"
                             "ascend_fixed_operator_costs.yml.")
    parser.add_argument("--std-ratio-config", type=str, default=None,
                        help="YAML of per-operator std/mean ratios, keyed "
                             "model -> op -> target: ratio. When set, each "
                             "predicted mean is turned into a random draw "
                             "Normal(mean, ratio*mean) (clamped >=0). One file "
                             "per cluster; e.g. simulator/"
                             "operator_regressor_configs/"
                             "ascend_fixed_operator_std_ratio.yml.")
    parser.add_argument("--std-sample-mode", type=str, default="both",
                        choices=["both", "time", "energy"],
                        help="Which predicted values the std-ratio sampling "
                             "applies to (needs --std-ratio-config). Sampling "
                             "TIME feeds the cross-rank sync waits and adds a "
                             "straggler premium (~+10-15%% on short steps); "
                             "'energy' keeps time deterministic while still "
                             "modeling energy spread. Default: both.")
    parser.add_argument("--n-span-steps", type=int, default=12,
                        help="Forward-step count after which model-forward "
                             "operators switch from span to accumulated (acc) "
                             "time/energy regressor targets. The pre_models / "
                             "post_models ops (prepare_inputs, token_sampler, "
                             "dp_coordinate_batch) always use span. Steps "
                             "1..n_span_steps use span; steps > n_span_steps use "
                             "acc. Default: 12.")
    return parser.parse_args()


# Parse args BEFORE patching so KV-cache flags propagate.
args = _parse_args()

# Patches MUST apply before any vllm import.
from simulator_v001 import patches
# num_blocks is the single source of truth; derive the byte budget from it so
# Worker.determine_available_memory() returns a value consistent with the
# actual block count.
KV_CACHE_BYTES = patches.estimate_kv_cache_bytes(args.model, args.num_blocks)
patches.apply_all(kv_cache_bytes=KV_CACHE_BYTES, num_blocks=args.num_blocks)

# Route per-rank view logs. Setting the module attribute here — before any
# InProcessExecutor instance runs a step — guarantees the first
# performance_estimation() call picks it up.
if args.sim_output_dir is not None:
    from pathlib import Path as _Path
    from simulator_v001 import inprocess_executor as _inp_exec
    _inp_exec.SIM_OUTPUT_DIR = _Path(args.sim_output_dir).resolve()

# Point the cost model (regressor_tools) at the requested inputs. Set the
# module attributes here — once, before any step runs — so every prediction
# reads from these paths. Any arg left unset keeps regressor_tools' in-repo
# default.
from simulator_v001 import regressor_tools as _rt
if args.regressor_folder is not None:
    _rt.REGRESSOR_FOLDER = os.path.abspath(args.regressor_folder)
if args.shape_compute_folder is not None:
    _rt.SHAPE_COMPUTE_DIR = os.path.abspath(args.shape_compute_folder)
if args.operator_config is not None:
    _rt.OPERATOR_CONFIG_PATH = os.path.abspath(args.operator_config)
if args.archi_config is not None:
    _rt.ARCHI_CONFIG_PATH = os.path.abspath(args.archi_config)
if args.fixed_cost_config is not None:
    _rt.FIXED_COST_CONFIG_PATH = os.path.abspath(args.fixed_cost_config)
if args.std_ratio_config is not None:
    _rt.STD_RATIO_CONFIG_PATH = os.path.abspath(args.std_ratio_config)
if args.std_sample_mode is not None:
    _rt.STD_SAMPLE_MODE = args.std_sample_mode
if args.n_span_steps is not None:
    _rt.N_SPAN_STEPS = args.n_span_steps

# Warm the cost-model caches NOW, in this (APIServer) process, before
# run_server() forks the DP EngineCore subprocesses. vLLM forks by default,
# so the forked children inherit these warm caches via copy-on-write — the
# heavy joblib regressors load ONCE here and are shared read-only across all
# DP ranks instead of each subprocess reloading them on its first step.
# Skipped when no regressor folder was given (cost model then errors lazily).
if _rt.REGRESSOR_FOLDER is not None:
    print(f"[sim-server] preloading regressors from {_rt.REGRESSOR_FOLDER} ...",
          flush=True)
    _rt.preload_regressors(args.model)
    print("[sim-server] regressor preload complete", flush=True)

# PER-CLUSTER regressors: point performance_estimation at the tuning
# run's cluster model + manifest, and pre-warm EVERY manifest folder in
# this (APIServer) process so forked DP children inherit the loaded
# models copy-on-write (same rationale as the preload above).
if args.cluster_model is not None and args.regressors_map is not None:
    from simulator_v001 import inprocess_executor as _ipe
    _ipe.CLUSTER_MODEL_PATH = os.path.abspath(args.cluster_model)
    _ipe.REGRESSORS_MAP_PATH = os.path.abspath(args.regressors_map)
    if args.cluster_calibration is not None:
        _ipe.CLUSTER_CALIBRATION_PATH = os.path.abspath(
            args.cluster_calibration)
        print(f"[sim-server] cluster-level step-total calibration: "
              f"{_ipe.CLUSTER_CALIBRATION_PATH}", flush=True)
    import yaml as _yaml
    _map = _yaml.safe_load(open(_ipe.REGRESSORS_MAP_PATH)) or {}
    for _cn, _folder in sorted(_map.items()):
        print(f"[sim-server] preloading {_cn} regressors from {_folder} ...",
              flush=True)
        _rt.preload_regressors(args.model, regressor_folder=_folder)
    print(f"[sim-server] per-cluster regressors armed "
          f"({len(_map)} clusters; fallback="
          f"{_rt.REGRESSOR_FOLDER})", flush=True)
elif (args.cluster_model is None) != (args.regressors_map is None):
    raise SystemExit("--cluster-model and --regressors-map must be "
                     "given TOGETHER")
elif args.cluster_calibration is not None:
    raise SystemExit("--cluster-calibration needs --cluster-model/"
                     "--regressors-map (the step's cluster assignment)")

# CALIBRATION-ONLY clustering (decoupled cluster count for the factors).
if args.calibration_cluster_model is not None:
    from simulator_v001 import inprocess_executor as _ipe3
    _ipe3.CALIBRATION_CLUSTER_MODEL_PATH = os.path.abspath(
        args.calibration_cluster_model)
    print(f"[sim-server] calibration-only cluster model: "
          f"{_ipe3.CALIBRATION_CLUSTER_MODEL_PATH}", flush=True)

# PER-SHAPE step-error calibration (overrides the cluster constants;
# lazy-loaded in the EngineCore at the first step).
if args.step_error_regressors is not None:
    from simulator_v001 import inprocess_executor as _ipe2
    _ipe2.STEP_ERROR_REGRESSORS_PATH = os.path.abspath(
        args.step_error_regressors)
    print(f"[sim-server] per-shape step-error calibration: "
          f"{_ipe2.STEP_ERROR_REGRESSORS_PATH}", flush=True)

# Best-effort unlink of the cross-DP shared-memory segment at APIServer
# shutdown. Each DP subprocess also self-registers cleanup via atexit in
# dp_state._ensure_shm, so this is defense-in-depth for the parent case.
import atexit as _atexit
from simulator_v001 import dp_state as _dp_state
_atexit.register(_dp_state.cleanup)


def main() -> int:
    # Late imports so patches are applied before vllm.* sees anything.
    from vllm.entrypoints.openai.api_server import run_server
    from vllm.entrypoints.openai.cli_args import make_arg_parser, validate_parsed_serve_args
    from vllm.utils.argparse_utils import FlexibleArgumentParser

    # Build the EngineArgs through vllm's own CLI parser so all defaults are
    # populated correctly (chunked prefill, async_scheduling, etc.).
    vllm_parser = make_arg_parser(FlexibleArgumentParser())
    cli = [
        "--model", args.model,
        "--host", args.host,
        "--port", str(args.port),
        "--dtype", "bfloat16",
        "--load-format", "dummy",
        "--disable-log-stats",
        "--max-num-seqs", str(args.max_num_seqs),
        "--gpu-memory-utilization", "0.1",
        "--tensor-parallel-size", str(args.tp),
        "--pipeline-parallel-size", str(args.pp),
        "--data-parallel-size", str(args.dp),
        "--served-model-name", args.model,
    ]
    if not args.no_enforce_eager:
        cli.append("--enforce-eager")
    if not args.prefix_caching:
        cli.append("--no-enable-prefix-caching")
    if args.max_model_len is not None:
        cli += ["--max-model-len", str(args.max_model_len)]
    if args.hf_overrides:
        cli += ["--hf-overrides", args.hf_overrides]
    if args.max_num_batched_tokens is not None:
        cli += ["--max-num-batched-tokens", str(args.max_num_batched_tokens)]
    # Always use our InProcessExecutor (subclass of UniProcExecutor) — it
    # handles TP=PP=1 just like UniProcExecutor would, and TP/PP>1 by
    # building N in-process workers and dispatching collective_rpc serially.
    cli += [
        "--distributed-executor-backend",
        "simulator_v001.inprocess_executor.InProcessExecutor",
    ]
    if args.ep:
        cli += ["--enable-expert-parallel"]
    vllm_args = vllm_parser.parse_args(cli)
    validate_parsed_serve_args(vllm_args)

    gib = KV_CACHE_BYTES / (1024 ** 3)
    from simulator_v001 import inprocess_executor as _inp_exec
    print(f"[sim-server] starting on http://{args.host}:{args.port} "
          f"for {args.model} "
          f"(dp={args.dp} tp={args.tp} pp={args.pp} ep={'on' if args.ep else 'off'} "
          f"num_blocks={args.num_blocks} "
          f"kv_cache_bytes={KV_CACHE_BYTES} = {gib:.2f} GiB derived from num_blocks) "
          f"sim_output_dir={_inp_exec.SIM_OUTPUT_DIR}",
          flush=True)
    asyncio.run(run_server(vllm_args))
    return 0


if __name__ == "__main__":
    sys.exit(main())
