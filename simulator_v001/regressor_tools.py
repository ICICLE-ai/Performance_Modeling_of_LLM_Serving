"""Predict a rank's per-step time / energy cost from the trained operator
regressors.

Designed to be called from inprocess_executor.performance_estimation, which
already holds `vllm_config` and the per-rank views. `vllm_config` is the
single source for the model name, the HF config, and the parallelism
degrees — no AutoConfig re-load, no separate distributed_config/model_name
args.

Pipeline (call the four functions in order):

  1. generate_rank_ordered_operator_list(vllm_config)
       → the flat, ordered list of operators this rank executes in one
         forward step (expanded from architecture_config/model_archi_configs.yml,
         with comm ops gated by the parallelism degree).

  2. calculate_all_operators_input_variables(ops, vllm_config, rank_view)
       → for each operator, the x-feature dict its regressor expects.
         Computation ops use the per-model shape-compute module under
         SHAPE_COMPUTE_DIR/<short>.py; comm ops are derived from the
         rank_view + model/parallelism config.

  3. generate_predicted_operator_ordered_list(op_inputs, regressor_folder)
       → each operator annotated with (time_us, energy_uj) from the
         tree-based regressors. regressor_folder defaults to REGRESSOR_FOLDER
         (server.py --regressor-folder); no path is guessed.

  4. sync_all_ranks_predicted_operator_ordered_list({"{dp}_{tp}_{pp}": pred_list})
       → align the ranks at each collective: insert a per-rank `sync` wait
         (time_us = group_max_arrival - this_rank_arrival) before a comm op
         when that rank arrives early. The wait is over the rank's DP group
         (dispatch/combine/coordinate) or TP group (all_reduce/all_gather),
         read from the "{dp}_{tp}_{pp}" key. Takes/returns {rank_key: list}.

Operator names, block structure, and the parallelism gating all follow
architecture_config/model_archi_configs.yml. x/y column names follow
operator_regressor_configs/infer_columns_config.yml.
"""

from __future__ import annotations

# Single-thread the model libs BEFORE they are imported — the trained
# regressors were fit with n_jobs=-1, and letting RF/XGB spawn worker pools
# on every predict makes a 391-op step take minutes. Per-row inference is
# tiny; parallelism only adds pool-spawn overhead here.
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import importlib
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import yaml

# ── Configurable paths (overridable by server.py via CLI args) ─────────────
# Reassign these module attributes before the first cost-model call to point
# the four inputs elsewhere (server.py does this from --regressor-folder,
# --shape-compute-folder, --operator-config, --archi-config). The defaults
# below are the in-repo locations.
SIM_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SIM_DIR)

# model_archi_configs.yml — per-model operator execution order.
ARCHI_CONFIG_PATH = os.path.join(
    SIM_DIR, "architecture_config", "model_archi_configs.yml")
# infer_columns_config.yml — per-operator x/y regressor columns.
OPERATOR_CONFIG_PATH = os.path.join(
    SIM_DIR, "operator_regressor_configs", "infer_columns_config.yml")
# computation shape-compute modules FOLDER (one <short>.py per model).
SHAPE_COMPUTE_DIR = os.path.join(
    SIM_DIR, "regressor_input_shape_compute", "computation")
# <cluster>_fixed_operator_costs.yml — hard-coded costs for operators that
# have NO trained regressor (too few samples to fit one, e.g.
# dp_coordinate_batch), keyed model → operator → {target: value}. One file per
# cluster; point server.py --fixed-cost-config at the right one. Default is the
# Ascend set.
FIXED_COST_CONFIG_PATH = os.path.join(
    SIM_DIR, "operator_regressor_configs", "ascend_fixed_operator_costs.yml")
# <cluster>_fixed_operator_std_ratio.yml — per-operator std/mean ratio for
# each target, keyed model → operator → {target: ratio}. When set, the
# predicted mean is turned into a random draw: value ~ Normal(mean, ratio×mean)
# (clamped ≥ 0), modeling per-invocation variance. One file per cluster; set
# via server.py --std-ratio-config. Default None → NO sampling, the raw
# predicted mean is returned.
STD_RATIO_CONFIG_PATH: str | None = None
# Which predicted values the std-ratio sampling applies to when
# STD_RATIO_CONFIG_PATH is set: "both" (default), "time", or "energy".
# NOTE: sampling TIME feeds the cross-rank sync (waits = group max of draws),
# which adds a straggler premium (~+10-15% on short steps); sampling only
# ENERGY keeps time deterministic (no premium) while still modeling the
# per-step energy spread. Set via server.py --std-sample-mode.
STD_SAMPLE_MODE: str = "both"
# Explicit trained-regressor FOLDER for the served model, e.g.
#   sampling_data/ascend/Mixtral-8x7B/regressors
# Set explicitly via server.py --regressor-folder (no path guessing).
REGRESSOR_FOLDER: str | None = None

# Step at which model-forward operators switch from span-level to accumulated
# (acc) time/energy targets. The pre_models / post_models operators
# (prepare_inputs, token_sampler, dp_coordinate_batch) ALWAYS use span. Every
# other (model-forward) operator uses span for the first N_SPAN_STEPS forward
# steps and acc thereafter — span captures the early/warmup per-op cost, acc
# the steady-state amortized cost once the run settles. Set from server.py
# --n-span-steps (default 12). None disables the switch (always span).
N_SPAN_STEPS: int | None = 12

SUMMARY_FILENAME = "tunning_summary.csv"

# ── Model-name resolution (full HF name → short shape/regressor name) ──────
# The shape-compute modules and sampling_data/<cluster>/<short> folders use
# a short name that differs from the full HF id for Mixtral.
MODEL_SHORT_NAME = {
    "mistralai/Mixtral-8x7B-Instruct-v0.1": "Mixtral-8x7B",
    "Qwen/Qwen3-30B-A3B": "Qwen3-30B-A3B",
    "Qwen/Qwen3-235B-A22B": "Qwen3-235B-A22B",
}


def _short_name(model_name: str) -> str:
    """Short name for the shape-compute module + regressor folder."""
    if model_name in MODEL_SHORT_NAME:
        return MODEL_SHORT_NAME[model_name]
    # Fallback: last path component (works for the Qwen ids).
    return model_name.split("/")[-1]


# ── Pull model name + parallelism straight from vllm_config ─────────────────
def _model_name(vllm_config) -> str:
    """Full HF id of the served model."""
    return vllm_config.model_config.model


def _distributed_config(vllm_config) -> list:
    """[dp, pp, tp, ep] from vllm_config.parallel_config. ep is the
    expert-parallel FLAG (bool) — the shape-compute funcs branch on it."""
    pc = vllm_config.parallel_config
    return [pc.data_parallel_size, pc.pipeline_parallel_size,
            pc.tensor_parallel_size, bool(pc.enable_expert_parallel)]


# ── Operator families / targets ────────────────────────────────────────────
COMM_OPS = {
    "all_gatherv_dispatch",
    "dp_coordinate_batch",
    "logits_all_gather",
    "reduce_scatterv_combine",
    "tp_all_reduce",
}

# What each parallelism degree must exceed for a comm op to be real. A comm
# op whose degree is 1 is a no-op and is dropped from the ordered list.
COMM_PARALLELISM_GATE = {
    "tp_all_reduce": "tp",
    "logits_all_gather": "tp",
    "all_gatherv_dispatch": "dp",
    "reduce_scatterv_combine": "dp",
    "dp_coordinate_batch": "dp",
}

# Comm ops that never get a cross-rank `sync` wait spliced in. dp_coordinate_batch
# is the step's FIRST operator (pre_models), so all ranks reach it at t=0 —
# there is nothing to wait for.
_NO_SYNC_COMM_OPS = {"dp_coordinate_batch"}

# Regressor targets. Runtime ops train time (µs) + energy (µJ) at BOTH a
# span level (the op's own single-invocation cost) and an acc level
# (accumulated / steady-state cost); comm ops train time only.
RUNTIME_SPAN_TARGETS = ["span_time_mean", "span_energy_mean"]  # (µs, µJ)
RUNTIME_ACC_TARGETS = ["acc_time_mean", "acc_energy_mean"]     # (µs, µJ)
RUNTIME_TARGETS = RUNTIME_SPAN_TARGETS   # back-compat default (span-level)
COMM_TARGETS = ["time_mean(us)"]                              # (µs); no energy


def _runtime_targets(scope: str, step_index: int | None) -> list:
    """Span vs acc runtime targets for a model-forward operator.

    - model-level ops (pre_models / post_models, scope == "model") → always
      span.
    - layer-level ops (scope == "layer") → span for the first N_SPAN_STEPS
      forward steps, acc afterwards. If N_SPAN_STEPS is None or step_index is
      unknown, stays span.
    """
    if scope == "model":
        return RUNTIME_SPAN_TARGETS
    if (N_SPAN_STEPS is not None and step_index is not None
            and step_index > N_SPAN_STEPS):
        return RUNTIME_ACC_TARGETS
    return RUNTIME_SPAN_TARGETS


# op-name set of pre_models + post_models (span-only) per model, cached.
_MODEL_LEVEL_OPS_CACHE: dict = {}


def _model_level_ops(model_name: str) -> set:
    """Operators in the model's pre_models + post_models blocks — the
    step-level ops that always use span targets (never switch to acc)."""
    if model_name not in _MODEL_LEVEL_OPS_CACHE:
        spec = _load_archi_config().get(model_name, {})
        ops = set(spec.get("pre_models", []) or []) \
            | set(spec.get("post_models", []) or [])
        _MODEL_LEVEL_OPS_CACHE[model_name] = ops
    return _MODEL_LEVEL_OPS_CACHE[model_name]

VOCAB_PAD = 64


# ── Config loaders ─────────────────────────────────────────────────────────
_ARCHI_CACHE: dict | None = None


def _load_archi_config() -> dict:
    """Parsed model_archi_configs.yml, cached (keyed by nothing — the path is
    fixed for a run; reassigning ARCHI_CONFIG_PATH resets via preload)."""
    global _ARCHI_CACHE
    if _ARCHI_CACHE is None:
        with open(ARCHI_CONFIG_PATH) as f:
            _ARCHI_CACHE = yaml.safe_load(f)
    return _ARCHI_CACHE


# Parsed fixed_operator_costs.yml, cached (keyed by path so a reassigned
# FIXED_COST_CONFIG_PATH reloads).
_FIXED_COST_CACHE: dict = {}


def _load_fixed_costs() -> dict:
    """Parsed fixed_operator_costs.yml (model → op → {target: value}), cached.
    Returns {} if the file is unset or missing — a regressor-less op then
    falls back to zero cost, as before. The missing-file case is cached too:
    this runs per operator INSTANCE per step, and an os.path.exists on every
    call cost ~2.6 ms/step in stat() alone."""
    path = FIXED_COST_CONFIG_PATH
    if not path:
        return {}
    if path not in _FIXED_COST_CACHE:
        _FIXED_COST_CACHE[path] = {}
        if os.path.exists(path):
            with open(path) as f:
                _FIXED_COST_CACHE[path] = yaml.safe_load(f) or {}
    return _FIXED_COST_CACHE[path]


def _fixed_cost(model_name: str, op: str) -> dict | None:
    """Hard-coded {target: value} for a regressor-less op on this model, or
    None if not present in fixed_operator_costs.yml."""
    entry = _load_fixed_costs().get(model_name, {})
    vals = entry.get(op)
    return dict(vals) if vals else None


def _idle_power() -> float | None:
    """Idle power (µJ/µs = W) from the fixed-cost config's top-level
    `idle_power`. Seeds the running power in the energy-fill pass so the step's
    first op (dp_coordinate_batch), which has no predecessor, still gets an
    energy = idle_power × its time. None if unset → that op stays energy None."""
    val = _load_fixed_costs().get("idle_power")
    return float(val) if val is not None else None


# Parsed fixed_operator_std_ratio.yml, cached by path.
_STD_RATIO_CACHE: dict = {}


def _load_std_ratios() -> dict:
    """Parsed fixed_operator_std_ratio.yml (model → op → {target: ratio}),
    cached. Returns {} if the file is unset or missing — predictions then stay
    at the mean (no sampling). Missing-file case cached too (see
    _load_fixed_costs)."""
    path = STD_RATIO_CONFIG_PATH
    if not path:
        return {}
    if path not in _STD_RATIO_CACHE:
        _STD_RATIO_CACHE[path] = {}
        if os.path.exists(path):
            with open(path) as f:
                _STD_RATIO_CACHE[path] = yaml.safe_load(f) or {}
    return _STD_RATIO_CACHE[path]


def _std_ratios_for_op(model_name: str, op: str) -> dict | None:
    """{target: std/mean ratio} for an op on this model, or None if not present
    in fixed_operator_std_ratio.yml. Blank (null) ratios are dropped."""
    vals = _load_std_ratios().get(model_name, {}).get(op)
    if not vals:
        return None
    kept = {t: float(r) for t, r in vals.items() if r is not None}
    return kept or None


def _sample_normal(mean: float | None, ratio: float | None) -> float | None:
    """Draw one value ~ Normal(mean, ratio×mean), clamped to ≥ 0. Returns the
    mean unchanged when it or the ratio is missing / non-positive std."""
    if mean is None or ratio is None:
        return mean
    std = abs(ratio) * abs(mean)
    if std <= 0.0:
        return mean
    return max(0.0, float(np.random.normal(mean, std)))


def pad_vocab_size(vocab_size: int, pad_to: int = VOCAB_PAD) -> int:
    """Pad up to the nearest multiple of `pad_to` (matches vLLM's
    VocabParallelEmbedding)."""
    return ((vocab_size + pad_to - 1) // pad_to) * pad_to


def get_block_size() -> int:
    """KV-cache block size. vLLM defaults to 16 across these deployments."""
    return 16


def get_model_config(hf_config) -> list:
    """model_config = [hidden_dim, heads, kv_heads, experts, intermediate_size,
                       top_k, vocab_size, block_size, head_dim].

    Takes the already-loaded HF config (vllm_config.model_config.hf_config) —
    no AutoConfig.from_pretrained re-load. vocab_size is padded to a multiple
    of 64 (vLLM VocabParallelEmbedding). Index 8 (head_dim) is appended for
    shape-compute funcs that need the true per-head width (Qwen3 q/k_norm).
    """
    hidden_dim = hf_config.hidden_size
    heads = hf_config.num_attention_heads
    kv_heads = getattr(hf_config, "num_key_value_heads", heads)
    # Generalized across MoE families: Mixtral uses num_local_experts,
    # Qwen3 uses num_experts, DeepSeek uses num_routed_experts.
    experts = (getattr(hf_config, "num_local_experts", None)
               or getattr(hf_config, "num_experts", None)
               or getattr(hf_config, "num_routed_experts", 0))
    # Prefer moe_intermediate_size for MoE-only models (Qwen3, DeepSeek);
    # fall back to intermediate_size for Mixtral etc.
    intermediate_size = (getattr(hf_config, "moe_intermediate_size", None)
                         or hf_config.intermediate_size)
    top_k = getattr(hf_config, "num_experts_per_tok", 0)
    vocab_size = pad_vocab_size(hf_config.vocab_size)

    block_size = get_block_size()

    # head_dim: prefer explicit field (Qwen3 sets 128 even though
    # hidden//heads = 64); fall back to hidden_dim // heads.
    head_dim = getattr(hf_config, "head_dim", None) or (hidden_dim // heads)

    return [hidden_dim, heads, kv_heads, experts, intermediate_size,
            top_k, vocab_size, block_size, head_dim]


_SHAPE_MODULE_CACHE: dict = {}


def _load_shape_module(model_name: str, module_name: str | None = None):
    """Load the per-model computation shape-compute module from
    SHAPE_COMPUTE_DIR/<name>.py (by file path, so the folder is fully
    configurable and need not be an importable package).

    module_name: the module FILENAME (without .py) as stated by the
    caller's CONFIG ("shape_compute_module" key) — the config is the
    source of truth whenever a caller has one. Only callers without a
    config fall back to the derived short name. Cached per name +
    directory."""
    short = module_name or _short_name(model_name)
    key = (SHAPE_COMPUTE_DIR, short)
    if key not in _SHAPE_MODULE_CACHE:
        path = os.path.join(SHAPE_COMPUTE_DIR, f"{short}.py")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"shape-compute module not found: {path}")
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            f"_shape_{short.replace('-', '_').replace('.', '_')}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _SHAPE_MODULE_CACHE[key] = mod
    return _SHAPE_MODULE_CACHE[key]


# ── 1. Ordered operator list ───────────────────────────────────────────────
def generate_rank_ordered_operator_list(vllm_config) -> list:
    """Flat, ordered operator list for ONE forward step of this rank.

    Expands the 5 blocks in model_archi_configs.yml:
        pre_models + pre_layers + (per_layer × num_layers)
                   + post_layers + post_models
    and drops any communication operator whose gating parallelism degree
    is 1 (a TP=1 tp_all_reduce, a DP=1 dispatch, etc. is a no-op).

    Args:
        vllm_config: model name + parallelism come from here
            (model_config.model, parallel_config.{dp,pp,tp}_size).

    Returns:
        list[str] of operator names, WITH repeats, in execution order.
    """
    model_name = _model_name(vllm_config)
    dp, pp, tp, ep = _distributed_config(vllm_config)
    degree = {"dp": dp, "pp": pp, "tp": tp}

    archi = _load_archi_config()
    if model_name not in archi:
        raise KeyError(
            f"'{model_name}' not in {ARCHI_CONFIG_PATH}. "
            f"Known: {sorted(archi.keys())}")
    spec = archi[model_name]
    num_layers = int(spec["num_layers"])

    def _blocks(*names):
        out = []
        for n in names:
            out.extend(spec.get(n, []) or [])
        return out

    ordered = []
    ordered += _blocks("pre_models", "pre_layers")
    per_layer = spec.get("per_layer", []) or []
    for _ in range(num_layers):
        ordered += per_layer
    ordered += _blocks("post_layers", "post_models")

    # Gate comm ops: keep only when the matching parallelism degree > 1.
    gated = []
    for op in ordered:
        gate = COMM_PARALLELISM_GATE.get(op)
        if gate is not None and degree.get(gate, 1) <= 1:
            continue
        gated.append(op)
    return gated


# ── 2. Per-operator input variables ────────────────────────────────────────
def _local_vocab_size(vocab_size: int, tp: int) -> int:
    """Padded vocab per TP rank — used for embedding/logitsProcessor
    `vocab_per_tp` and logits_all_gather `local_dim`."""
    return pad_vocab_size(vocab_size) // tp


def _comm_input_variables(op: str, model_config: list,
                          distributed_config: list, rank_view: dict) -> dict:
    """x-feature dict for a communication operator, from rank_view + config.

    Column names follow operator_regressor_configs/infer_columns_config.yml.
    NOTE: the token-count mappings (total_tokens vs rank_tokens vs processes)
    follow the sampling-side definitions; verify against sampling/communication
    if the numbers look off.
    """
    dp, pp, tp, ep = distributed_config
    hidden_dim = model_config[0]
    top_k = model_config[5]
    vocab_size = model_config[6]

    num_tokens = int(rank_view.get("total_tokens", 0))     # this DP/rank batch
    num_reqs = int(rank_view.get("num_reqs", 0))
    world_tokens = int(rank_view.get("world_total_tokens", num_tokens))

    if op == "dp_coordinate_batch":
        # [dp_size, num_tokens]
        return {"dp_size": dp, "num_tokens": num_tokens}

    if op == "tp_all_reduce":
        # [tp_size, hidden_dim, total_tokens]
        return {"tp_size": tp, "hidden_dim": hidden_dim,
                "total_tokens": num_tokens}

    if op == "logits_all_gather":
        # [tp_size, local_dim, num_reqs]
        return {"tp_size": tp,
                "local_dim": _local_vocab_size(vocab_size, tp),
                "num_reqs": num_reqs}

    if op in ("all_gatherv_dispatch", "reduce_scatterv_combine"):
        # [total_tokens, hidden_dim, top_k, rank_tokens, processes]
        # The EP all-to-all spans the DP process group:
        #   total_tokens = WORLD token count (rank_view world_total_tokens)
        #   rank_tokens  = this rank's tokens (rank_view total_tokens)
        #   processes    = DP ways (dp)  — matches the sampled `processes`
        #                  column (=2 for the dp=2 Mixtral runs)
        return {"total_tokens": world_tokens, "hidden_dim": hidden_dim,
                "top_k": top_k, "rank_tokens": num_tokens,
                "processes": dp}

    raise ValueError(f"unknown communication operator: {op}")


def _input_context(vllm_config, rank_view: dict,
                   shape_module: str | None = None) -> tuple:
    """The shared, per-step context every operator's input build needs
    (model identity/config, shape module, model-level op set, the 4 step
    features) — computed once per (rank, step)."""
    model_name = _model_name(vllm_config)
    distributed_config = _distributed_config(vllm_config)
    model_config = get_model_config(vllm_config.model_config.hf_config)
    # shape_module: the caller's CONFIG value ("shape_compute_module")
    # when it has one — configs are authoritative over derived names
    shape_mod = _load_shape_module(model_name, shape_module)
    # pre_models / post_models ops always use span; the rest switch to acc
    # after N_SPAN_STEPS. Tag each op so generate_predicted picks the
    # target set.
    model_level = _model_level_ops(model_name)
    # inputs_shape = the 4 step features for the computation shape-compute
    # functions. total_kv_blocks = the REAL KV blocks the scheduled
    # requests occupy this step (atten_total_req_blocks), NOT the cache
    # capacity (atten_total_kv_blocks). 4th element = the step's REAL
    # world tokens (3-dim would silently fall back to dp * num_tokens —
    # wrong for imbalanced steps).
    num_tokens = int(rank_view.get("total_tokens", 0))
    num_reqs = int(rank_view.get("num_reqs", 0))
    total_kv_blocks = int(rank_view.get("atten_total_req_blocks", 0))
    world_tokens = int(rank_view.get("world_total_tokens", num_tokens))
    inputs_shape = [num_tokens, num_reqs, total_kv_blocks, world_tokens]
    return (model_name, distributed_config, model_config, shape_mod,
            model_level, inputs_shape)


def _single_operator_input(op: str, ctx: tuple, rank_view: dict) -> dict:
    """The x-feature item of ONE operator (see
    calculate_all_operators_input_variables for the schema)."""
    (model_name, distributed_config, model_config, shape_mod,
     model_level, inputs_shape) = ctx
    num_tokens, num_reqs, total_kv_blocks, world_tokens = inputs_shape
    scope = "model" if op in model_level else "layer"
    # Regressor-less ops (too few samples to fit a tree, e.g.
    # dp_coordinate_batch) carry a hard-coded {target: value} from
    # fixed_operator_costs.yml; generate_predicted uses it in place of a
    # prediction. None for ops that have a trained regressor.
    fixed = _fixed_cost(model_name, op)
    # {target: std/mean ratio} for turning the predicted mean into a random
    # draw in generate_predicted. None when no ratio is configured.
    std_ratio = _std_ratios_for_op(model_name, op)
    if op in COMM_OPS:
        x = _comm_input_variables(op, model_config,
                                  distributed_config, rank_view)
        return {"operator": op, "family": "comm", "scope": scope,
                "x": x, "fixed_cost": fixed, "std_ratio": std_ratio}
    fn = getattr(shape_mod, op, None)
    if fn is None:
        raise AttributeError(
            f"shape-compute module for '{model_name}' has no "
            f"function '{op}'")
    shapes, names = fn(distributed_config, model_config, inputs_shape)
    x = dict(zip(names, shapes))
    # Every runtime operator's x carries the 4 STEP features
    # (uniform schema, mirroring the sampler's decoder):
    # num_tokens = LOCAL batch, num_reqs, total_kv_blocks, and
    # global_total_tokens = the step's world tokens. Naive-EP
    # semantics (vLLM Path B): the moe kernel runs AFTER the
    # AllGatherV dispatch and processes the GATHERED rows — its
    # regressor learns that from global_total_tokens (the
    # sampler measures moe at that row count via the comm_patch
    # shape emulation); no per-op override needed.
    x.setdefault("num_tokens", num_tokens)
    x.setdefault("num_reqs", num_reqs)
    x.setdefault("total_kv_blocks", total_kv_blocks)
    x.setdefault("global_total_tokens", world_tokens)
    return {"operator": op, "family": "runtime", "scope": scope,
            "x": x, "fixed_cost": fixed, "std_ratio": std_ratio}


def calculate_all_operators_input_variables(ordered_ops: list,
                                            vllm_config,
                                            rank_view: dict,
                                            shape_module: str | None
                                            = None) -> list:
    """Compute the regressor x-feature dict for every operator in the list.

    Computation ops call the per-model shape-compute module; communication
    ops are derived from rank_view + model/distributed config.

    Args:
        ordered_ops: output of generate_rank_ordered_operator_list().
        vllm_config: model + parallelism source (model_config.hf_config,
            model_config.model, parallel_config).
        rank_view: this rank's per-step view (compute_rank_view output) —
            provides total_tokens, num_reqs, atten_total_req_blocks,
            world_total_tokens, etc.

    Returns:
        list[dict] parallel to ordered_ops:
            {"operator": name, "family": "runtime"|"comm", "x": {name: value}}
    """
    ctx = _input_context(vllm_config, rank_view, shape_module)
    return [_single_operator_input(op, ctx, rank_view) for op in ordered_ops]


# ── 3. Predicted (time, energy) per operator ────────────────────────────────
# Cache: folder → {summary_df, {(op, model_name): loaded_forced-single-thread}}
_SUMMARY_CACHE: dict = {}
_MODEL_CACHE: dict = {}


def _force_single_thread(model):
    """Set n_jobs=1 on the estimator and its sub-estimators so predict()
    doesn't spawn a worker pool (the trained models default to n_jobs=-1)."""
    if hasattr(model, "n_jobs"):
        model.n_jobs = 1
    for est in getattr(model, "estimators_", []) or []:
        if hasattr(est, "n_jobs"):
            est.n_jobs = 1
    return model


def _load_summary(folder: str) -> pd.DataFrame:
    if folder not in _SUMMARY_CACHE:
        _SUMMARY_CACHE[folder] = pd.read_csv(
            os.path.join(folder, SUMMARY_FILENAME))
    return _SUMMARY_CACHE[folder]


def _load_model(folder: str, op: str, model_name: str):
    key = (folder, op, model_name)
    if key not in _MODEL_CACHE:
        path = os.path.join(folder, f"{op}_{model_name}.joblib")
        _MODEL_CACHE[key] = _force_single_thread(joblib.load(path))
    return _MODEL_CACHE[key]


XGB_MODEL_NAME = "xgboost"
# Prefer XGBoost for prediction SPEED. A MultiOutputRegressor(XGB) predicts an
# entire forest in one compiled C call (~0.35 ms), whereas sklearn
# RandomForest loops over 500 Python tree objects (~26 ms) — ~75x slower per
# operator, and this dominates the per-step cost model (9 RF ops ≈ 240 ms of a
# 258 ms step). Across ALL trained folders XGB's relative error stays within
# this tolerance of the best (usually RF) model on every operator/target — the
# worst gap measured is ~1.1pp, most are <1pp, and XGB is actually more
# accurate on ~half — so preferring XGB is essentially free in accuracy while
# ~50x faster. We fall back to the most-accurate model only if a (future
# retrained) XGB were worse by more than the tolerance.
XGB_PREFERENCE_TOL = 0.02


def _select_model(op_rows, target: str) -> str:
    """Model name to use for `target` on this operator.

    ALWAYS XGBoost when trained (user decision 2026-09-20): a sklearn
    random-forest single-row predict costs ~30 ms per call, and the two
    RF picks that slipped past the old tolerance (cluster_4
    prepare_inputs mean targets, XGB worse by ~1pp) were the dominant
    per-step cost spike of the whole simulator. Falls back to the
    lowest-error model only when no XGBoost row exists at all.
    """
    xgb_rows = op_rows[op_rows["model"] == XGB_MODEL_NAME]
    if not xgb_rows.empty:
        return XGB_MODEL_NAME
    errs = op_rows["best_error"].apply(lambda s: json.loads(s)[target])
    return op_rows.loc[errs.idxmin(), "model"]


# Resolved single-output estimator per (folder, op, target) — pure metadata
# memoization (summary row filtering, best_error JSON parsing, model choice
# and estimator indexing never change for a given folder), NOT a cache of
# predicted values: every step still runs the real estimator predicts.
# Without it the pandas/JSON bookkeeping re-done per step dominated the
# per-step cost (~24 ms of ~29 ms on PowerMoE).
_ESTIMATOR_CACHE: dict = {}


def _resolve_estimator(folder: str, op: str, target: str):
    """The single-output estimator predicting `target` for `op` from
    `folder`, resolved once and memoized. Raises KeyError when the operator
    is absent from the summary (callers use that to fall back to fixed
    costs)."""
    key = (folder, op, target)
    est = _ESTIMATOR_CACHE.get(key)
    if est is None:
        df = _load_summary(folder)
        op_rows = df[df["operator"] == op]
        if op_rows.empty:
            raise KeyError(
                f"operator '{op}' not in {folder}/{SUMMARY_FILENAME}")
        known_targets = list(
            json.loads(op_rows.iloc[0]["best_error"]).keys())
        if target not in known_targets:
            raise ValueError(f"target '{target}' not trained for '{op}' "
                             f"(known: {known_targets})")
        # XGBoost-preferred model for THIS target (falls back to
        # lowest-error).
        best = _select_model(op_rows, target)
        model = _load_model(folder, op, best)
        # The trained models are MultiOutputRegressor(RF|XGB) with one
        # inner estimator per y-column; the wrapper's .predict() would
        # evaluate ALL output estimators when we need just this one. The
        # estimator order matches the trained y-column order (= the
        # best_error dict key order).
        est = model.estimators_[known_targets.index(target)]
        # XGBoost: predict through the RAW booster — the sklearn
        # wrapper's per-call attr()/config lookups cost ~10x the tree
        # walk itself for single rows (numerically identical output:
        # no early stopping was used in training, so the full
        # iteration range applies either way).
        import xgboost as _xgb
        if isinstance(est, _xgb.XGBRegressor):
            booster = est.get_booster()
            # preference order: direct XGBoost C API → treelite GTIL →
            # booster wrapper. GTIL benchmarks ~3x faster in isolation
            # but measured SLOWER inside the engine process (per-step
            # task execution 21 ms vs 13 ms) — trust the in-situ number.
            fast = _make_fast_xgb_predict(booster) \
                or _make_treelite_predict(booster)
            est = ("fast", fast) if fast is not None else ("xgb", booster)
        else:
            # sklearn random forest: its own single-row .predict costs
            # ~30 ms for 500 trees (per-call machinery dominates) —
            # THE per-step cost spike wherever _select_model picked RF.
            # treelite walks the SAME trees in ~0.1 ms.
            fast = _make_treelite_sklearn_predict(est)
            est = ("fast", fast) if fast is not None else ("sk", est)
        _ESTIMATOR_CACHE[key] = est
    return est


def _make_treelite_sklearn_predict(estimator):
    """treelite GTIL predictor for one sklearn tree ensemble (random
    forest) — identical trees, compact inference. Probe-verified against
    estimator.predict; None (caller keeps sklearn) on failure."""
    try:
        import treelite
        from treelite import gtil
        tl_model = treelite.sklearn.import_model(estimator)

        def predict(Xarr):
            arr = np.ascontiguousarray(Xarr, dtype=np.float32)
            return np.asarray(
                gtil.predict(tl_model, arr, nthread=1)).reshape(-1)

        probe = np.arange(estimator.n_features_in_,
                          dtype=np.float64).reshape(1, -1)
        want = np.asarray(estimator.predict(probe)).reshape(-1)
        got = predict(probe)
        if not np.allclose(want, got, rtol=1e-4, atol=1e-4):
            return None
        return predict
    except Exception:
        return None


def _make_treelite_predict(booster):
    """Single-matrix predictor through treelite GTIL for one booster —
    a compact, cache-friendly copy of the trees. Verified against
    booster.inplace_predict on a probe row (float32 tolerance); returns
    None (caller falls back) when treelite is unavailable or disagrees."""
    try:
        import treelite
        from treelite import gtil
        tl_model = treelite.frontend.from_xgboost(booster)

        def predict(Xarr):
            arr = np.ascontiguousarray(Xarr, dtype=np.float32)
            return np.asarray(
                gtil.predict(tl_model, arr, nthread=1)).reshape(-1)

        probe = np.arange(booster.num_features(),
                          dtype=np.float64).reshape(1, -1)
        want = np.asarray(booster.inplace_predict(probe)).reshape(-1)
        got = predict(probe)
        if not np.allclose(want, got, rtol=1e-4, atol=1e-4):
            return None
        return predict
    except Exception:
        return None


def _make_fast_xgb_predict(booster):
    """Direct C-API single-matrix predictor for one booster, bypassing
    xgboost's Python inplace_predict wrapper (which rebuilds a class,
    JSON-encodes the array interface and validates inputs on EVERY call —
    ~10x the tree walk for single rows). Verified against
    booster.inplace_predict on a probe row at build time; returns None
    (caller falls back to the wrapper) when the C call is unavailable or
    disagrees."""
    import ctypes
    try:
        from xgboost.core import _LIB, _check_call
        num_features = booster.num_features()
        config = json.dumps({
            "type": 0, "training": False, "iteration_begin": 0,
            "iteration_end": 0, "strict_shape": False,
            "cache_id": 0, "missing": float("nan")}).encode()
        handle = booster.handle

        def predict(Xarr):
            arr = np.ascontiguousarray(Xarr, dtype=np.float64)
            interface = json.dumps({
                "data": (arr.ctypes.data, True),
                "shape": arr.shape, "typestr": "<f8", "version": 3,
            }).encode()
            shape_p = ctypes.POINTER(ctypes.c_uint64)()
            dims = ctypes.c_uint64()
            preds_p = ctypes.POINTER(ctypes.c_float)()
            _check_call(_LIB.XGBoosterPredictFromDense(
                handle, ctypes.c_char_p(interface),
                ctypes.c_char_p(config), None,
                ctypes.byref(shape_p), ctypes.byref(dims),
                ctypes.byref(preds_p)))
            n = 1
            for i in range(dims.value):
                n *= shape_p[i]
            return np.ctypeslib.as_array(preds_p, shape=(n,)).copy()

        probe = np.arange(num_features, dtype=np.float64).reshape(1, -1)
        want = np.asarray(booster.inplace_predict(probe)).reshape(-1)
        got = predict(probe).reshape(-1)
        if not np.allclose(want, got, rtol=1e-5, atol=1e-6):
            return None
        return predict
    except Exception:
        return None


def _predict_batch(X: list, folder: str, op: str, targets: list) -> list:
    """Batched predict for one operator over the feature matrix `X`.

    Predicts ONLY the requested targets, each through its memoized
    single-output estimator (see _resolve_estimator).

    Returns [[t0, t1, …], …], one inner list per row of X, in `targets` order.
    Raises KeyError if the operator is absent from the summary.
    """
    estimators = [_resolve_estimator(folder, op, t) for t in targets]
    Xarr = np.asarray(X, dtype=float)
    cols = []
    for kind, predictor in estimators:
        if kind == "fast":
            col = predictor(Xarr)
        elif kind == "xgb":
            col = predictor.inplace_predict(Xarr)
        else:
            col = predictor.predict(Xarr)
        cols.append(np.asarray(col).reshape(-1))
    stacked = np.stack(cols, axis=1)
    return stacked.tolist()


_X_COLUMNS_CACHE: dict | None = None


def _x_columns(op: str) -> list:
    """Ordered x-column names for `op` from infer_columns_config.yml — the
    exact feature order the regressor was trained with. Cached."""
    global _X_COLUMNS_CACHE
    if _X_COLUMNS_CACHE is None:
        with open(OPERATOR_CONFIG_PATH) as f:
            cfg = yaml.safe_load(f)
        _X_COLUMNS_CACHE = {k: v["x_columns"] for k, v in cfg.items()}
    return _X_COLUMNS_CACHE[op]


def generate_predicted_operator_ordered_list(op_inputs: list,
                                             step_index: int | None = None,
                                             regressor_folder: str | None = None
                                             ) -> list:
    """Predict (time_us, energy_uj) for each operator via the regressors.

    Uses a PER-STEP cache — a fresh empty dict created (renewed) on every call,
    i.e. once per step. Every repeated instance of an operator in one step has
    the SAME input row (all decoder layers are identical and share the step's
    batch), so each distinct (operator, input-row) is predicted exactly ONCE
    per step and cached for all its instances. A ~391-op step collapses to ~1
    predict per distinct operator (16 for Mixtral). The cache is not kept across
    steps — input shapes change step to step (e.g. attention's total_kv_blocks
    grows as sequences lengthen), so a cross-step cache would mostly miss and
    grow unboundedly.

    Runtime targets are chosen per operator by _runtime_targets(scope,
    step_index): pre_models/post_models ops always use span; model-forward ops
    use span for the first N_SPAN_STEPS steps and acc afterwards. Comm ops always
    use COMM_TARGETS.

    The regressors predict the MEAN; when a std/mean ratio is configured for the
    op's target (each op's "std_ratio", from fixed_operator_std_ratio.yml), the
    returned value is an independent random draw per operator instance:
        value ~ Normal(mean, ratio × mean), clamped to ≥ 0
    so the ~N repeated layers each get their own sampled cost. With no ratio the
    value stays at the predicted mean.

    Args:
        op_inputs: output of calculate_all_operators_input_variables() — each
            item carries "scope" (span/acc choice), "fixed_cost", and
            "std_ratio".
        step_index: this forward pass's global step index (e.g.
            patches.CURRENT_STEP). Compared against N_SPAN_STEPS to decide
            span-vs-acc for layer ops. None → always span.
        regressor_folder: the trained-regressor folder (holds
            tunning_summary.csv + <op>_<model>.joblib). Defaults to the
            module-level REGRESSOR_FOLDER (set by server.py --regressor-folder).

    Returns:
        list[dict] parallel to op_inputs:
            {"operator", "family", "time_us", "energy_uj"}
        energy_uj is None for comm ops (no energy regressor trained).
        Operators with no trained regressor (e.g. dp_coordinate_batch) take
        their mean from fixed_operator_costs.yml (via each op's "fixed_cost"),
        or 0 cost if absent there too.
    """
    folder = regressor_folder or REGRESSOR_FOLDER
    if not folder:
        raise ValueError(
            "no regressor folder configured — set REGRESSOR_FOLDER "
            "(server.py --regressor-folder) or pass regressor_folder=")

    # A renewed EMPTY per-step cache: (op, input-row) → (time_mean, energy_mean,
    # time_ratio, energy_ratio). It holds the MEAN prediction plus the std/mean
    # ratio for the target actually used (span/acc), computed once per distinct
    # operator this step. The per-instance random draw happens later, in the
    # fill loop, so repeated layers each get an independent sample.
    step_cache: dict = {}

    keys: list = [None] * len(op_inputs)
    distinct: dict[str, dict[tuple, str]] = {}   # op → {row: family}
    op_scope: dict[str, str] = {}                # op → scope (deterministic)
    op_fixed: dict[str, dict | None] = {}        # op → fixed {target: value}
    op_ratio: dict[str, dict | None] = {}        # op → {target: std/mean ratio}
    for i, item in enumerate(op_inputs):
        op = item["operator"]
        cols = _x_columns(op)
        row = tuple(float(item["x"][c]) for c in cols)
        keys[i] = (op, row)
        distinct.setdefault(op, {})[row] = item["family"]
        op_scope[op] = item.get("scope", "layer")
        op_fixed[op] = item.get("fixed_cost")
        op_ratio[op] = item.get("std_ratio")

    for op, rows in distinct.items():
        family = next(iter(rows.values()))
        targets = (COMM_TARGETS if family == "comm"
                   else _runtime_targets(op_scope[op], step_index))
        # std/mean ratio for the time (targets[0]) and energy (targets[1])
        # targets actually used this step — None when not configured.
        ratios = op_ratio.get(op) or {}
        time_ratio = ratios.get(targets[0])
        energy_ratio = ratios.get(targets[1]) if len(targets) > 1 else None
        uniq_rows = list(rows.keys())
        X = [list(r) for r in uniq_rows]
        try:
            preds = _predict_batch(X, folder, op, targets)
        except (KeyError, FileNotFoundError):
            # Operator absent from the regressor summary (too few samples to
            # fit a tree, e.g. dp_coordinate_batch). Use its hard-coded value
            # from fixed_operator_costs.yml if present, else 0 cost.
            fixed = op_fixed.get(op)
            if fixed is not None:
                cell = (float(fixed.get(targets[0], 0.0)),
                        float(fixed[targets[1]]) if len(targets) > 1
                        and targets[1] in fixed else None,
                        time_ratio, energy_ratio)
            else:
                cell = (0.0, None, None, None)
            for r in uniq_rows:
                step_cache[(op, r)] = cell
            continue
        for r, p in zip(uniq_rows, preds):
            time_mean = float(p[0])
            energy_mean = float(p[1]) if len(p) > 1 else None
            step_cache[(op, r)] = (time_mean, energy_mean,
                                   time_ratio, energy_ratio)

    # Fill every item — drawing an independent sample per instance from
    # Normal(mean, ratio×mean) when a std ratio is configured (else the mean).
    # STD_SAMPLE_MODE gates which value is sampled: "time", "energy", or
    # "both". The non-sampled value stays at the predicted mean.
    sample_time = STD_SAMPLE_MODE in ("both", "time")
    sample_energy = STD_SAMPLE_MODE in ("both", "energy")
    out: list = [None] * len(op_inputs)
    for i, item in enumerate(op_inputs):
        time_mean, energy_mean, time_ratio, energy_ratio = step_cache[keys[i]]
        out[i] = {"operator": item["operator"], "family": item["family"],
                  "time_us": (_sample_normal(time_mean, time_ratio)
                              if sample_time else time_mean),
                  "energy_uj": (_sample_normal(energy_mean, energy_ratio)
                                if sample_energy else energy_mean)}
    return out


# ── Fused, pipelined input-build + predict ─────────────────────────────────
# Small worker pool for the per-operator predict tasks: the booster calls
# release the GIL, so shape building of later operators genuinely overlaps
# the predicts of earlier ones, and different operators' predicts run in
# parallel with each other.
_PREDICT_POOL = None

# Phase wall-times (seconds) of the most recent
# calculate_and_predict_operator_ordered_list call — read by the
# executor's SIM_STEP_TIMING accumulator.
LAST_TIMING: dict = {"build_submit": 0.0, "wait": 0.0}


def _predict_pool():
    global _PREDICT_POOL
    if _PREDICT_POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        # 6 workers = the measured sweet spot for ~13 tasks of ~0.2 ms
        # (fewer starves the pipeline, more just adds GIL/dispatch cost)
        _PREDICT_POOL = ThreadPoolExecutor(max_workers=6,
                                           thread_name_prefix="op_predict")
    return _PREDICT_POOL


def _reset_predict_pool_after_fork() -> None:
    # A forked child inherits the executor OBJECT but none of its worker
    # threads — submits would hang forever. Drop it so the child lazily
    # builds its own pool on first use.
    global _PREDICT_POOL
    _PREDICT_POOL = None


os.register_at_fork(after_in_child=_reset_predict_pool_after_fork)


def _op_predict_task(folder: str, op: str, row: tuple, targets: list,
                     fixed: dict | None, time_ratio, energy_ratio) -> tuple:
    """Predict one operator's (time_mean, energy_mean) — the per-op cell of
    generate_predicted_operator_ordered_list's step cache, same fallback to
    fixed costs when the operator has no trained regressor."""
    _t0 = time.perf_counter()
    try:
        p = _predict_batch([list(row)], folder, op, targets)[0]
    except (KeyError, FileNotFoundError):
        if fixed is not None:
            return (float(fixed.get(targets[0], 0.0)),
                    float(fixed[targets[1]]) if len(targets) > 1
                    and targets[1] in fixed else None,
                    time_ratio, energy_ratio)
        return (0.0, None, None, None)
    finally:
        # diagnostic: summed EXECUTION time of the step's tasks (vs the
        # main thread's wait — the gap is pool scheduling/wake latency)
        LAST_TIMING["task_exec"] = LAST_TIMING.get("task_exec", 0.0) \
            + (time.perf_counter() - _t0)
    time_mean = float(p[0])
    energy_mean = float(p[1]) if len(p) > 1 else None
    return (time_mean, energy_mean, time_ratio, energy_ratio)


def calculate_and_predict_operator_ordered_list(
        ordered_ops: list, vllm_config, rank_view: dict,
        step_index: int | None = None,
        regressor_folder: str | None = None,
        shape_module: str | None = None) -> list:
    """Fused, PIPELINED equivalent of
    calculate_all_operators_input_variables →
    generate_predicted_operator_ordered_list, with identical output.

    Differences are purely about speed:
      * each DISTINCT operator's x row is built ONCE (repeated layer
        instances of one step share the same row — the assumption the
        per-step predict cache always relied on) instead of once per
        instance;
      * as soon as an operator's row exists, its time+energy predict is
        submitted to a small thread pool, so the shape building of the
        NEXT operators runs in parallel with the (GIL-releasing) booster
        predicts of the previous ones.

    The per-instance std-ratio sampling still happens sequentially at the
    end, exactly as in generate_predicted_operator_ordered_list.
    """
    folder = regressor_folder or REGRESSOR_FOLDER
    if not folder:
        raise ValueError(
            "no regressor folder configured — set REGRESSOR_FOLDER "
            "(server.py --regressor-folder) or pass regressor_folder=")

    _t0 = time.perf_counter()
    LAST_TIMING["task_exec"] = 0.0
    ctx = _input_context(vllm_config, rank_view, shape_module)
    # SIM_PREDICT_SERIAL=1 → run every predict inline on the calling
    # thread instead of the worker pool. On a mostly-idle node the pool
    # workers' cores downclock between the short per-step bursts, while
    # the busy-loop thread's core stays at full frequency — serial on
    # the hot core can beat parallel on cold ones.
    serial = os.environ.get("SIM_PREDICT_SERIAL") == "1"
    pool = None if serial else _predict_pool()

    # one item + one in-flight predict per DISTINCT operator
    items: dict[str, dict] = {}
    futures: dict[str, object] = {}
    cells: dict[str, tuple] = {}
    for op in ordered_ops:
        if op in items:
            continue
        item = _single_operator_input(op, ctx, rank_view)
        items[op] = item
        targets = (COMM_TARGETS if item["family"] == "comm"
                   else _runtime_targets(item["scope"], step_index))
        ratios = item.get("std_ratio") or {}
        cols = _x_columns(op)
        row = tuple(float(item["x"][c]) for c in cols)
        task_args = (folder, op, row, targets, item.get("fixed_cost"),
                     ratios.get(targets[0]),
                     ratios.get(targets[1]) if len(targets) > 1 else None)
        if serial:
            cells[op] = _op_predict_task(*task_args)
        else:
            futures[op] = pool.submit(_op_predict_task, *task_args)

    _t_submitted = time.perf_counter()
    if not serial:
        cells = {op: f.result() for op, f in futures.items()}
    _t_done = time.perf_counter()
    # phase wall-times of the LAST call, for the executor's SIM_STEP_TIMING
    # breakdown: build+submit / wait-for-workers / instance fill
    LAST_TIMING["build_submit"] = _t_submitted - _t0
    LAST_TIMING["wait"] = _t_done - _t_submitted

    # Fill every instance — same per-instance sampling semantics as
    # generate_predicted_operator_ordered_list.
    sample_time = STD_SAMPLE_MODE in ("both", "time")
    sample_energy = STD_SAMPLE_MODE in ("both", "energy")
    out: list = [None] * len(ordered_ops)
    for i, op in enumerate(ordered_ops):
        time_mean, energy_mean, time_ratio, energy_ratio = cells[op]
        item = items[op]
        out[i] = {"operator": op, "family": item["family"],
                  "time_us": (_sample_normal(time_mean, time_ratio)
                              if sample_time else time_mean),
                  "energy_uj": (_sample_normal(energy_mean, energy_ratio)
                                if sample_energy else energy_mean)}
    return out


# ── Predictor daemon ────────────────────────────────────────────────────────
def predictor_daemon_loop(conn, ordered_ops: list, model_name: str,
                          hf_config, parallel: tuple) -> None:
    """Run the fused input-build + predict loop in a DEDICATED process.

    Rationale: inside the multi-GB EngineCore process the very same
    predict code measured 5-10x slower than in a small process (memory-
    system interference from the engine's heap), across every backend
    and threading variant. A forked child inherits the preloaded models
    copy-on-write, stays small and hot, and serves one request per step
    over the pipe.

    Protocol: recv (rank_view, step_index, regressor_folder) → send
    (predicted operator list, LAST_TIMING snapshot). recv None → exit.
    """
    from types import SimpleNamespace
    dp, pp, tp, ep = parallel
    mock_config = SimpleNamespace(
        model_config=SimpleNamespace(model=model_name, hf_config=hf_config),
        parallel_config=SimpleNamespace(
            data_parallel_size=dp, pipeline_parallel_size=pp,
            tensor_parallel_size=tp, enable_expert_parallel=ep))
    while True:
        try:
            message = conn.recv()
        except EOFError:
            break
        if message is None:
            break
        rank_view, step_index, regressor_folder = message
        try:
            out = calculate_and_predict_operator_ordered_list(
                ordered_ops, mock_config, rank_view,
                step_index=step_index, regressor_folder=regressor_folder)
            conn.send((out, dict(LAST_TIMING)))
        except Exception as error:                     # report, keep serving
            conn.send(error)


# ── Launch-time warmup ──────────────────────────────────────────────────────
def preload_regressors(model_name: str,
                       regressor_folder: str | None = None) -> None:
    """Warm the module caches so the FIRST performance_estimation() step
    doesn't pay the ~15 s cold model-load.

    Call this from server.py at launch (APIServer process) AFTER the config
    paths are set and BEFORE run_server() forks the DP EngineCore subprocesses.
    vLLM forks by default (VLLM_WORKER_MULTIPROC_METHOD=fork), so the forked
    children inherit these warm caches via copy-on-write — the heavy joblib
    models are loaded ONCE in the parent and shared read-only across DP ranks
    (no per-subprocess reload, no memory duplication).

    Loads:
      - the archi-config YAML          (_ARCHI_CACHE via _load_archi_config)
      - the x-columns config           (_X_COLUMNS_CACHE)
      - this model's shape module      (_SHAPE_MODULE_CACHE)
      - the regressor summary          (_SUMMARY_CACHE)
      - the best-per-target joblib model for every operator in the summary
        (_MODEL_CACHE) — exactly the set generate_predicted_… will use.

    Args:
        model_name: full HF id (selects the shape module).
        regressor_folder: trained-regressor folder; defaults to REGRESSOR_FOLDER.
    """
    folder = regressor_folder or REGRESSOR_FOLDER
    if not folder:
        raise ValueError(
            "preload_regressors: no regressor folder — set REGRESSOR_FOLDER "
            "(server.py --regressor-folder) or pass regressor_folder=")

    # Small configs (cheap, but warm them so nothing loads mid-step).
    _load_archi_config()
    _load_fixed_costs()
    _load_std_ratios()
    _load_shape_module(model_name)
    # Warm the x-columns cache.
    with open(OPERATOR_CONFIG_PATH) as _f:
        _cfg = yaml.safe_load(_f)
    global _X_COLUMNS_CACHE
    _X_COLUMNS_CACHE = {k: v["x_columns"] for k, v in _cfg.items()}

    # The expensive part: load each operator's per-target joblib(s) — EXACTLY
    # the models generate_predicted_operator_ordered_list will pick via
    # _select_model (XGBoost-preferred). RF joblibs are never loaded unless an
    # op has no XGB within tolerance, so the warm cache holds essentially only
    # the fast XGB models. Layer ops may use span OR acc targets over a run
    # (N_SPAN_STEPS switch), so warm both; model-level ops only ever use span.
    model_level = _model_level_ops(model_name)
    df = _load_summary(folder)
    for op in df["operator"].unique():
        op_rows = df[df["operator"] == op]
        known = list(json.loads(op_rows.iloc[0]["best_error"]).keys())
        if op in COMM_OPS:
            targets = list(COMM_TARGETS)
        elif op in model_level:
            targets = list(RUNTIME_SPAN_TARGETS)
        else:
            targets = RUNTIME_SPAN_TARGETS + RUNTIME_ACC_TARGETS
        for t in targets:
            if t not in known:
                continue
            _load_model(folder, op, _select_model(op_rows, t))


# ── 4. Insert cross-rank sync markers before collectives ────────────────────
def _rank_groups(ranks: list) -> tuple[dict, dict]:
    """For each rank key "{dp}_{tp}_{pp}", the present ranks in its TP group and
    its DP group. A collective only spans ranks that share the OTHER two
    coordinates:
      - TP group → same (dp, pp), tp varies
      - DP group → same (tp, pp), dp varies
    Grouping is over the ranks actually present (no parallelism sizes needed).
    """
    coord = {r: r.split("_") for r in ranks}     # [dp, tp, pp]
    tp_group, dp_group = {}, {}
    for r in ranks:
        dp_r, tp_r, pp_r = coord[r]
        tp_group[r] = [o for o in ranks
                       if coord[o][0] == dp_r and coord[o][2] == pp_r]
        dp_group[r] = [o for o in ranks
                       if coord[o][1] == tp_r and coord[o][2] == pp_r]
    return tp_group, dp_group


def sync_all_ranks_predicted_operator_ordered_list(
        rank_pred_lists: dict) -> dict:
    """Align the ranks at every collective by inserting per-rank wait markers.

    A collective only starts once every rank in its COMMUNICATION GROUP has
    reached it, so a rank that arrives early must WAIT for the slowest one in
    that group. The group depends on the collective (COMM_PARALLELISM_GATE):
      - dp_coordinate_batch, all_gatherv_dispatch, reduce_scatterv_combine
        → the rank's DP group (all compatible DP ranks)
      - tp_all_reduce, logits_all_gather
        → the rank's TP group (all compatible TP ranks)

    Every rank shares the same operator order, so the k-th comm op is the same
    collective across ranks. Walking them in lockstep with a running per-rank
    wall-clock (arrival time), at each comm op:

        wait_r = max(arrival over r's group for THIS collective) - arrival_r

    and, when wait_r > 0, a `sync` item is spliced in FRONT of that rank's comm
    op with time_us = wait_r (energy_uj None — waiting burns no compute energy).
    The wait advances that rank's clock to the group max, so the group enters
    the collective aligned; divergence then re-accrues until the next one.

    Args:
        rank_pred_lists: {"{dp}_{tp}_{pp}": pred_list}, each the output of
            generate_predicted_operator_ordered_list for that rank. The key
            encodes the rank's (dp, tp, pp) coordinates, used to build the
            TP / DP communication groups.

    Returns:
        {"{dp}_{tp}_{pp}": list} — each rank's list with its `sync` waits
        spliced in. `sync` item: {"operator": "sync", "for": <comm_op>,
        "family": "sync", "time_us": wait, "energy_uj": ...}.

        As a final pass, every entry that had energy_uj None (comm ops and the
        sync waits) is charged the previous operator's power × its own time.
        The running power is seeded with the fixed-cost config's top-level
        `idle_power`, so the step's first op (dp_coordinate_batch, no
        predecessor) gets idle_power × its time; if idle_power is unset it
        stays energy_uj None.
    """
    ranks = list(rank_pred_lists)
    if not ranks:
        return {}

    tp_group, dp_group = _rank_groups(ranks)

    out = {r: [] for r in ranks}
    arrival = {r: 0.0 for r in ranks}           # running wall-clock per rank
    length = len(rank_pred_lists[ranks[0]])
    for idx in range(length):
        items = {r: rank_pred_lists[r][idx] for r in ranks}
        # Same ordering across ranks → this position is a collective for all.
        # dp_coordinate_batch is the step's FIRST op (pre_models): every rank
        # arrives at t=0, so it never needs a wait — skip its sync entirely.
        if items[ranks[0]]["family"] == "comm" \
                and items[ranks[0]]["operator"] not in _NO_SYNC_COMM_OPS:
            op = items[ranks[0]]["operator"]
            groups = dp_group if COMM_PARALLELISM_GATE.get(op) == "dp" \
                else tp_group
            # Snapshot arrivals so every rank aligns to the SAME group max.
            snap = dict(arrival)
            for r in ranks:
                grp = groups.get(r) or [r]
                max_arrival = max(snap[m] for m in grp)
                wait = max_arrival - snap[r]
                if wait > 0:
                    out[r].append({"operator": "sync",
                                   "for": items[r]["operator"],
                                   "family": "sync",
                                   "time_us": wait, "energy_uj": None})
                    arrival[r] = max_arrival     # aligned for the collective
        # Append each rank's op and advance its clock by the op's own time.
        for r in ranks:
            it = items[r]
            out[r].append(it)
            arrival[r] += it.get("time_us") or 0.0

    # Fill energy for the entries that carry none — comm ops (no energy
    # regressor) and the inserted sync waits — by charging them the PREVIOUS
    # operator's power (energy/time) for their own duration:
    #     energy_uj = prev_power * time_us,   prev_power = prev.energy / prev.time
    # Power runs forward per rank; filled ops keep the same power, so it tracks
    # the last operator that had real energy. The step's first op
    # (dp_coordinate_batch) has no predecessor → its energy stays None.
    idle_power = _idle_power()           # seeds the step's first op
    for lst in out.values():
        power = idle_power               # µJ/µs (= W) carried from the prev op
        for op in lst:
            t = op.get("time_us") or 0.0
            if op.get("energy_uj") is None and power is not None:
                op["energy_uj"] = power * t
            e = op.get("energy_uj")
            if e is not None and t > 0:
                power = e / t
    return out
