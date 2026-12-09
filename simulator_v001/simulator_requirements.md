# vLLM Inference Simulator — Requirements

## Three main points

The simulator exists to do three things, and **everything else in this
document is in service of these three**:

  1. **Disable the real forward computation.** No real GPU work — no
     `torch.matmul`, no NCCL, no KV-cache tensors, no kernel launches.
  2. **Keep the vLLM forward loop working.** The scheduler tick,
     continuous batching, batch queue, KV-block allocation/free, request
     lifecycle, and step iteration all continue to run normally using
     vLLM's real code paths (we do not re-implement them). The loop
     advances request state until each request finishes by `max_tokens`
     and then cleanly exits.
  3. **Capture each rank's per-step forward information.** For every
     scheduler step on every simulated rank, record what a real forward
     would have done: `num_reqs`, `num_tokens`, KV block IDs and counts,
     attention metadata shapes, MoE routing if applicable, the
     PP/TP/DP/EP rank context — the same data the existing
     `step_profiler` collects from a real server.

The rest of this document is the minimum set of monkey-patches, mock
objects, and bookkeeping rules needed to satisfy all three points
without re-implementing vLLM internals. **When in doubt, ask: does
this choice help disable real compute, keep the loop running, or
capture per-step info? If none, skip it.**

## Universal pattern: drop the transport, keep the logic

Every patch in this doc follows the same shape — **strip the
hardware/IPC transport, preserve the control-flow and data-placement
that the transport implemented**. The simulator never needs real
parallelism / real NCCL / real kernels / real IPC, but it MUST keep
every state machine vLLM relies on running through every branch.

| Layer | Transport we drop | Logic we keep running |
|---|---|---|
| Model compute | CUDA kernels, matmul, NCCL | scheduler ticks, KV-block accounting, request lifecycle |
| Distributed | `init_process_group`, NCCL all_reduce/bcast | rank coordinates, group sizes, sampled-token propagation between PP ranks |
| Executor IPC | `MessageQueue`, `collective_rpc` serialization, worker subprocesses | `Executor.execute_model` / `sample_tokens` return contracts, batch queue, Futures |
| Async scheduling | real GPU concurrency (overlapping batches) | `step_with_batch_queue` code path, deferred sampling, prefill/decode pipelining decisions |
| KV cache | tens-of-GB tensor allocation, paged-attention kernels | `KVCacheManager` block allocation/free, `block_table` metadata, `slot_mapping` shapes |

If you're tempted to skip a piece of logic because "it doesn't matter
without the transport" — STOP. The state machine on top of it almost
certainly does, and breaking it is how the loop hangs three steps
later in a way that's hard to debug. Same rule the other way: if
you're tempted to RE-IMPLEMENT a piece of transport because "the
logic needs it" — STOP. Replace the transport with an in-process
write or an already-done Future; the logic doesn't care which one it
got.

---

## Motivation

We need to project full-system performance for distributed deployments
we can't actually run — different cluster sizes, larger GPUs, alternate
DP/TP/PP/EP splits — without having to instantiate the hardware. By
keeping vLLM's real scheduler / batch-queue / continuous-batching logic
on the critical path and only replacing the GPU boundary, we get
realistic step-by-step request behavior; measured per-stage costs
(time, energy, comm) plugged in afterwards turn step traces into
performance projections.

---

## Build constraints (cross-cutting, HARD)

  - Implement on top of an unmodified vLLM 0.19 install (the
    `A100_vllm0190` / `H100_vllm0190` conda envs). Do NOT edit files
    under `miniconda3/envs/.../site-packages/vllm/`. All overrides
    must be monkey-patches applied at simulator-startup time, BEFORE
    any `vllm.*` import the engine relies on.
  - **Patch order matters**:
      1. Distributed stubs (so classes import on hosts with no CUDA).
      2. KV-cache + model-runner patches (so engine init doesn't try
         to malloc GPU buffers).
      3. Start the engine.
  - Reuse vLLM's real classes wherever possible:
      - `vllm.v1.core.sched.output.SchedulerOutput`
        (`v1/core/sched/output.py:179`)
      - `vllm.forward_context.ForwardContext` (`forward_context.py:188`)
      - `vllm.v1.kv_cache_interface.KVCacheConfig`
        (`v1/kv_cache_interface.py:475`)
      - `vllm.v1.request.Request` (`v1/request.py:58`)
      - `vllm.v1.outputs.ModelRunnerOutput` (`v1/outputs.py:218`)
    See `sampling/runtime_sampling/vllm0190/stage_sampling.py` for a
    working pattern of constructing these without launching workers.

---

# Point 1 — Disable the real forward computation

## 1.1 Mock the model-execution boundary

Patch the two methods that together drive a forward pass in vLLM V1:

  - `vllm.v1.worker.gpu_worker.Worker.execute_model`
    (`v1/worker/gpu_worker.py:743`, signature
    `(scheduler_output) -> ModelRunnerOutput | AsyncModelRunnerOutput | None`)
  - `vllm.v1.worker.gpu_model_runner.GPUModelRunner.execute_model`
    (`v1/worker/gpu_model_runner.py:3770`, signature
    `(scheduler_output, intermediate_tensors=None) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None`)
  - `vllm.v1.worker.gpu_worker.Worker.sample_tokens`
    (`v1/worker/gpu_worker.py:737`, signature
    `(grammar_output) -> ModelRunnerOutput | AsyncModelRunnerOutput`)
  - `vllm.v1.worker.gpu_model_runner.GPUModelRunner.sample_tokens`
    (`v1/worker/gpu_model_runner.py:4123`, same return type)

**Important V1 semantic**: `execute_model()` can return `None` and the
engine then calls `sample_tokens()` in a separate step. The state
machine uses `GPUModelRunner.execute_model_state` (initialized to
`None` at `gpu_model_runner.py:855`, set inside `execute_model` at
`:4101`, read+cleared inside `sample_tokens` at `:4126/4156/4158`).
The runtime check at `:3775` (NOT `:3770`, which is the method def)
enforces the protocol:
```python
# v1/worker/gpu_model_runner.py:3775
if self.execute_model_state is not None:
    raise RuntimeError(
        "State error: sample_tokens() must be called "
        "after execute_model() returns None."
    )
```
The simulator must either patch BOTH stages and respect this state
machine, or make the patched `execute_model` always return a
fully-formed `ModelRunnerOutput` (only viable in sync mode — async-sched
forces the two-stage path; see §2.8).

The mock body MUST:

  - Read the scheduler/forward-context bookkeeping it needs for Point 3
    (`num_reqs`, `num_scheduled_tokens` per request, KV block IDs,
    attention metadata shapes, rank context).
  - Build a `ModelRunnerOutput` shape-correct enough to satisfy Point 2
    (see "Build a ModelRunnerOutput" below).
  - Do NO real tensor work — no matmul, no kernel launches. Reading
    integer fields from `attn_metadata` (`num_actual_tokens`,
    `seq_lens.tolist()`, etc.) is fine; do NOT allocate new tensors.

## 1.2 No real KV-cache tensors (metadata only, manually sized)

Real KV-cache allocation is tens of GB of GPU memory. The simulator
only tracks the metadata the scheduler needs:

  - `num_blocks` (total budget) from a synthesized `KVCacheConfig`.
  - Per-request block-table entries (block IDs are integers).
  - `slot_mapping` / `seqused_k` / `block_table` shapes inside
    `AttentionMetadata` for shape-only bookkeeping.

Patches to prevent real allocation:

  - `GPUModelRunner.initialize_kv_cache(kv_cache_config)`
    (`v1/worker/gpu_model_runner.py:6769`) → no-op
  - `GPUModelRunner.initialize_kv_cache_tensors(...)`
    (`v1/worker/gpu_model_runner.py:6686`) → no-op

**KV cache size is set manually from the simulator config**, not
auto-profiled from available GPU memory. Patches:

  - `Worker.determine_available_memory()`
    (`v1/worker/gpu_worker.py:332`) → return the byte budget that
    would yield the configured `kv_cache_num_blocks`.
  - `GPUModelRunner.profile_run()`
    (`v1/worker/gpu_model_runner.py:5721`) → no-op.
  - `vllm.v1.core.kv_cache_utils.get_kv_cache_configs()`
    (`v1/core/kv_cache_utils.py:1508`) — alternative patch point to
    override `num_blocks` directly.

This decouples simulation from real hardware — we can simulate
"H200 with 144 GB" by just setting a bigger `kv_cache_num_blocks`,
even on a login node with no GPU.

## 1.3 No real distributed (no NCCL, no init_process_group)

  - NO real `torch.distributed.init_process_group` call.
  - NO real CUDA contexts.
  - NO real NCCL traffic.

The stubs required to make vLLM internals run despite the missing
torch.distributed / NCCL are load-bearing for Point 2's loop, so they
live under **§2.2 Distributed stubs** — not duplicated here.

## 1.4 Additional patches surfaced during implementation

These came up while building the PoC on a no-GPU login node; not
predictable from spec-reading alone:

  - **`torch.cuda.Stream` / `Event` / `current_stream` / `mem_get_info`**
    — `GPUModelRunner.__init__` calls `torch.cuda.Stream()` at
    `gpu_model_runner.py:591` even without any real forward.
    Stub these to no-op objects.
  - **`torch.accelerator.set_device_index` / `device_count`** — newer
    torch surface that vLLM 0.19 calls from `Worker.init_device`.
  - **Platform spoofing**: `vllm.platforms.current_platform.device_type`
    must read as `"cuda"` (otherwise `DeviceConfig.__post_init__` at
    `config/device.py:73` raises "Device string must not be empty"
    on a CPU-only host). Wrap a `CudaPlatformBase` subclass and bind
    it to `vllm.platforms.current_platform` BEFORE any vllm import
    that resolves the platform.
  - **`is_pin_memory_available()`** must return `False` — otherwise
    `LogitsProcessor._device_tensor` calls
    `torch.tensor(..., pin_memory=True)` which needs CUDA. Override
    on the platform stub.
  - **`Worker.init_device` / `load_model` / `compile_or_warm_up_model`
    / `initialize_from_config`** — full no-op replacements; the
    defaults all touch CUDA.
  - **`Worker.load_model` should attach a stub `nn.Module` to
    `model_runner.model`** — some downstream code reads `model_runner.model`
    even when no forward runs.

## 1.4b Multi-rank patches surfaced during distributed-config build

The single-rank PoC patches were necessary but not sufficient for
`tp/pp > 1`. Additional patches uncovered while making the HTTP server
work for TP=2 / PP=2 / TP=2×PP=2 / DP=2 configs:

  - **`EngineArgs._check_feature_supported`** at `arg_utils.py:2010`
    hard-codes "ray/mp/external_launcher" as the only PP-compatible
    backends — checked via `getattr(string, "supports_pp", False)`,
    so setting `supports_pp = True` on the executor class doesn't
    help. Patch the check to recognize our class-path backend.
  - **`EngineCore._initialize_kv_caches`** must pass
    `[kv_cache_config] * world_size` to `executor.initialize_from_config`
    (the executor indexes by `global_rank`). For single-rank a single-
    element list worked by coincidence; multi-rank needs N copies.
  - **`Worker.execute_dummy_batch`** (`gpu_worker.py:889`) — fires
    during DP idle-tick sync to keep DP groups in lock-step. Default
    impl calls `model_runner._dummy_run` which dereferences our
    distributed-group stubs in ways we don't fully cover. Stub to
    no-op (no real compute is needed for sync).
  - **PowerMoE-3b is a non-MoE-aware path even with `--enable-expert-parallel`**
    for this PoC — full EP testing requires expert-routing knowledge
    that's model-specific and out of scope for this initial test run.

## 1.5 Synthesize KVCacheConfig manually (avoid model-architecture walking)

The default `EngineCore._initialize_kv_caches` (`core.py:229`) calls
`executor.get_kv_cache_specs()` which walks the model's attention
layers — that requires the real model to be loaded. Since we skip
model loading (§1.4), we must replace `_initialize_kv_caches` with
one that synthesizes a valid `KVCacheConfig` from `model_config.hf_config`:

```python
spec = FullAttentionSpec(
    block_size=cache_cfg.block_size or 16,
    num_kv_heads=hf_config.num_key_value_heads or hf_config.num_attention_heads,
    head_size=hf_config.head_dim or hf_config.hidden_size // hf_config.num_attention_heads,
    dtype=torch.bfloat16,
)
layer_names = [f"layers.{i}.self_attn" for i in range(hf_config.num_hidden_layers)]
tensors = [KVCacheTensor(size=1, shared_by=[n]) for n in layer_names]
group = KVCacheGroupSpec(layer_names=layer_names, kv_cache_spec=spec)
return KVCacheConfig(num_blocks=NUM_BLOCKS, kv_cache_tensors=tensors, kv_cache_groups=[group])
```

This is what §1.2 meant by "KV cache size is set manually from the
simulator config" — the cleanest implementation point is overriding
`_initialize_kv_caches` itself, not just the lower-level
`get_kv_cache_configs`. **Single-group config is required** —
multiple kv_cache_groups triggers `HybridKVCacheCoordinator` which
asserts `len(attention_groups) > 1` and fails on standard models.

---

# Point 2 — Keep the vLLM forward loop working

## 2.1 Entry point / server

  - Stand up an HTTP server exposing the same OpenAI-compatible
    endpoints (`/v1/completions`, `/v1/chat/completions`) as
    `vllm serve`. Reuse `vllm.entrypoints.openai.api_server` and the
    `AsyncLLM` engine class — only patch the GPU-touching boundaries.
  - Driver path:
    HTTP request → `AsyncLLM.add_request()`
    (`v1/engine/async_llm.py:288`) → `EngineCore.add_request()` → the
    engine's step loop (`EngineCore.step()` at `v1/engine/core.py:380`
    or `step_with_batch_queue()` at line 421 if PP/async-sched
    enabled) → patched `Worker.execute_model()`.
  - The reference client
    `profiling/online_server/ascend/vllm0190/online_prompts.py` must
    drive the simulator with no modifications, including `--dummy-csv`
    and `ignore_eos` modes.
  - Accept the same JSON prompt-request shape and the same
    `--dummy-csv` CSV format (prompt, prompt_length, max_tokens) so
    workloads characterising the real server replay identically.
  - Honour `ignore_eos`. With placeholder tokens the engine cannot
    emit a real EOS, so `max_tokens` is the only stop signal that
    actually fires.

### Request / response shape

The simulator accepts the **standard OpenAI `/v1/completions` JSON
payload** unchanged — vLLM's real `OpenAIServingCompletion` handler is
on the request path, only the GPU boundary is mocked. Request +
response shapes below are the actual on-the-wire JSON observed from
the simulator HTTP server.

#### Minimal request

```json
{
  "model": "ibm-research/PowerMoE-3b",
  "prompt": "hello world",
  "max_tokens": 4,
  "temperature": 0.0,
  "ignore_eos": true
}
```

#### Full request schema (OpenAI-compatible, all fields the simulator accepts)

| Field | Type | Required | Meaning |
|---|---|---|---|
| `model` | string | yes | Served model name (`--served-model-name` value); must match the simulator's `--model` |
| `prompt` | string \| string[] \| int[] \| int[][] | one of `prompt` / `prompt_token_ids` / `messages` | Text input — tokenized at request time |
| `prompt_token_ids` | int[] | alt to `prompt` | Pre-tokenized input; `len(prompt_token_ids) == prompt_tokens` |
| `max_tokens` | int | yes (in practice) | Output token budget; the simulator's only stop signal |
| `n` | int | no, default 1 | Number of completions per prompt |
| `temperature` | float | no, default 1.0 | Sampling temperature (ignored content-wise by mock; scheduler still honors it) |
| `top_p` | float | no | Nucleus sampling threshold |
| `top_k` | int | no | Top-k sampling |
| `min_p` | float | no | Min-p sampling |
| `stop` | string \| string[] | no | Stop strings — won't fire because mock can't emit them |
| `stop_token_ids` | int[] | no | Stop token IDs — won't fire (we never emit a real EOS) |
| `ignore_eos` | bool | recommended `true` | Skip EOS check; with placeholder tokens, EOS never fires anyway |
| `logprobs` | int \| null | no | Number of logprobs per token; mock returns `null` |
| `prompt_logprobs` | int \| null | no | Logprobs over the prompt; mock returns `null` |
| `seed` | int | no | RNG seed |
| `presence_penalty` | float | no | Honored by sampler logic; output content still meaningless |
| `frequency_penalty` | float | no | Same |
| `repetition_penalty` | float | no | Same |
| `stream` | bool | no, default false | Server Sent Events streaming (works through real vLLM streaming path) |
| `user` | string | no | Free-form user id (logged) |
| `priority` | int | no | Request priority for the scheduler |
| `extra_args` | object | no | Passes through to `SamplingParams.extra_args` (e.g. `kv_transfer_params`) |

#### Full response schema (vLLM 0.19 actual output)

```jsonc
{
  "id": "cmpl-87fc26e3288cda4c",          // server-assigned request id
  "object": "text_completion",            // OpenAI object type
  "created": 1782822805,                  // unix timestamp at request time
  "model": "ibm-research/PowerMoE-3b",    // echoes the served model name

  "choices": [
    {
      "index": 0,                         // 0-based completion index (n=1 → only 0)
      "text": "8888",                     // generated text — N "8"s for N tokens
                                          //   (token id 42 → "8" in PowerMoE BPE)
      "logprobs": null,                   // null unless logprobs requested (mock: always null)
      "finish_reason": "length",          // always "length" with placeholder tokens
                                          //   (other possible: "stop", "length", "abort")
      "stop_reason": null,                // populated only if a stop string fired (never here)
      "token_ids": null,                  // populated only if echo_token_ids requested
      "prompt_logprobs": null,            // null unless prompt_logprobs requested
      "prompt_token_ids": null            // populated only if echo_token_ids requested
    }
  ],

  "service_tier": null,                   // OpenAI-compat; vLLM always null
  "system_fingerprint": null,             // OpenAI-compat; vLLM always null

  "usage": {
    "prompt_tokens": 1,                   // from tokenizer on the input
    "completion_tokens": 3,               // == max_tokens (mock emits 1 per step)
    "total_tokens": 4,                    // prompt + completion
    "prompt_tokens_details": null         // OpenAI-compat (cached_tokens etc.); vLLM: null
  },

  "kv_transfer_params": null              // P/D-disagg connector params; null unless using KV connector
}
```

#### Field-level behavior notes specific to the simulator

| Field | Simulator-specific behavior |
|---|---|
| `choices[i].text` | Always `"8" * completion_tokens` for PowerMoE-3b (token id 42 = `"8"`). For other models the character differs — whatever token id 42 decodes to in that vocab. |
| `choices[i].finish_reason` | Always `"length"` because the mock can't emit EOS / stop tokens. `"stop"` and `"abort"` would only appear via client-side cancel. |
| `choices[i].logprobs` / `prompt_logprobs` | Always `null`. The mock returns `None` for these fields in `ModelRunnerOutput`; supporting non-null would require synthesizing logit distributions. |
| `usage.prompt_tokens` | Authoritative (real tokenizer ran). `len(prompt_text)` is NOT the same as `prompt_tokens`. |
| `usage.completion_tokens` | Always equals `max_tokens` under `ignore_eos=true` (one placeholder per step until budget). |
| `kv_transfer_params` | Always `null` unless KV-connector configured (out of scope for current PoC). |

#### Two ways to control prompt length

  - `"prompt": "<text>"` — fed through the real PowerMoE tokenizer
    (loaded from the HF snapshot; doesn't need model weights). The
    resulting `prompt_tokens` count depends on how the text tokenizes,
    NOT on `len(text)`. E.g. `"hi"` → 1 token, `"hello world"` → 2,
    `"the quick brown fox jumps over the lazy dog"` (43 chars) → 10 tokens.
  - `"prompt_token_ids": [int, ...]` — bypasses tokenization.
    `len(prompt_token_ids) == prompt_tokens` exactly. Use this to
    simulate specific prompt lengths without crafting a string:

```bash
curl -X POST http://127.0.0.1:8765/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ibm-research/PowerMoE-3b",
    "prompt_token_ids": ['"$(seq -s, 0 1023)"'],
    "max_tokens": 16,
    "ignore_eos": true
  }'
# → prompt_tokens=1024, completion_tokens=16, text="8888...8" (16 eights)
```

The `prompt_length` column in `dummy_prompts.csv` is **just a hint**
the original profiling script wrote — the simulator never reads it.
Actual `prompt_tokens` comes from running the prompt string through
the tokenizer at request time.

## 2.2 Distributed stubs (REQUIRED — explicit list)

vLLM internals call into `torch.distributed` and
`vllm.distributed.parallel_state` throughout the loop. Without these
stubs the engine crashes on first call. Patch them ALL before
constructing the engine:

  - **torch.distributed**
      - `is_initialized()` → `True`
      - `get_rank(group=None)` → simulator's current rank context
      - `get_world_size(group=None)` → from rank-table sizing
      - `init_process_group(...)` → no-op
      - `new_group(...)` → return a dummy group object (id holder)
      - `all_reduce(t, ...)` / `broadcast(t, src, ...)` / `barrier()` /
        `all_gather_into_tensor(...)` / `reduce_scatter_into_tensor(...)`
        → no-ops (single process, no cross-rank divergence to reconcile)
  - **vllm.distributed.parallel_state**
    (`distributed/parallel_state.py`):
      - `get_tp_group()` (line 1219), `get_pp_group()` (line 1238),
        `get_dp_group()` (line 1246) → return a stub `GroupCoordinator`
        whose `rank_in_group`, `world_size`, `is_first_rank`,
        `is_last_rank` are set from the simulator's current rank context.
      - `get_tensor_model_parallel_world_size()` (line 1830),
        `get_tensor_model_parallel_rank()` (line 1835), and the PP/DP
        equivalents → return values from the rank table.
  - **vllm.distributed.device_communicators.*** — patches needed to
    make per-rank comm objects construct without real NCCL.

The simulator updates the "current rank context" before invoking the
mock execute_model for each rank, so these stubs return rank-appropriate
values throughout each step.

## 2.3 Request object (real class, placeholder tokens)

Use the real `vllm.v1.request.Request` class. The bookkeeping fields
the scheduler and KV manager depend on are already there — fill them
with placeholders:

| Field | Source | Notes |
|---|---|---|
| `request_id` | from incoming HTTP request | reused as-is |
| `prompt_token_ids: list[int]` | `list(range(num_prompt_tokens))` placeholder | required; values never inspected for content |
| `num_prompt_tokens` | derived from the placeholder list | the real field name (NOT `prompt_length`) |
| `sampling_params` | from the HTTP request (`max_tokens`, `ignore_eos`, …) | scheduler reads `max_tokens` for stop condition |
| `max_tokens` | from `sampling_params.max_tokens` | set automatically by `Request.__init__` |
| `num_computed_tokens` | initialised to 0, advanced by the scheduler | the only stop signal we have |
| `output_token_ids` | read-only view; populated indirectly by the engine's output processor consuming our `sampled_token_ids` | **do NOT touch directly** |
| `pooling_params`, `lora_request`, `mm_features`, `cache_salt`, … | `None` / `[]` | optional; pass through as the HTTP request specifies |

KV-block allocation stays managed by the scheduler's `KVCacheManager`
(NOT a field on `Request` itself). The mock execute_model just respects
the block assignments that arrive in `scheduler_output`.

## 2.4 Build a `ModelRunnerOutput` that keeps the loop happy

The mock returns:

  - `req_ids: list[str]` — same order the engine expects (matches
    `scheduler_output` ordering).
  - `req_id_to_index: dict[str, int]` — reverse map.
  - `sampled_token_ids: list[list[int]]` — **one sampled token per req
    per step in the common case** (NOT one per scheduled prefill token):
      - Prefill in progress: emit `[]` for that req (scheduler keeps
        it in prefill state).
      - Prefill completing this step
        (`num_computed_tokens + num_scheduled == num_prompt_tokens`):
        emit ONE placeholder token.
      - Decode: emit ONE placeholder token per step.
      - Spec decode (k+1 per step) → non-goal in initial version.
  - Optional fields (`logprobs`, `prompt_logprobs_dict`,
    `pooler_output`, `kv_connector_output`, `ec_connector_output`,
    `num_nans_in_logits`, `cudagraph_stats`) → `None` or empty.

## 2.5 Per-step growing buffers: handle minimally, prefer counters

**The key idea is making the forward iteration loop keep working** —
nothing more. Per-step lists/buffers only need *just enough* state to
prevent the loop from crashing or stopping early. Don't reproduce real
model output for them.

Default to the **least-invasive** treatment, in priority order:

  1. **Ignore** the buffer if nothing the simulator cares about reads
     it downstream (grammar bitmasks, optional logprobs). Leave it
     `None` / empty.
  2. **Use a counter or shape-only placeholder** when something reads
     `len()` / iterates / index-checks the buffer but never inspects
     the content (e.g. `[num_reqs, 1]` shape of zeros). Counters beat
     dummy tensors — less allocation noise, clearer intent in logs.
  3. **Only supply real dummy content** when downstream code actually
     reads values (rare). Use the simplest value that satisfies the
     type signature.

Known per-step growing buffers (non-exhaustive — verify against the
vLLM version you're patching):

  - `Request._output_token_ids` ← fed by `sampled_token_ids` (covered
    by 2.4; placeholder ids are fine).
  - `Request._all_token_ids` ← grows in parallel via the same path.
  - `Request.spec_token_ids` ← only if spec-decode is on; otherwise
    ignore.
  - `prev_sampled_token_ids` in async-scheduling / PP-bcast paths —
    a `[num_reqs, 1]` zero tensor is enough (values unread).
  - `cudagraph_stats` and similar fields on `ModelRunnerOutput` —
    usually safe to leave `None`.
  - Sampler logprob outputs — leave `None` unless requested.

Workflow: implement bare-minimum mock first, run the simulator, patch
only the specific buffer the first `AttributeError`/`IndexError`/
`KeyError` traceback points at. Each fix should be a counter or
one-line placeholder, not a tensor reconstruction.

## 2.6 Finish conditions

With placeholder tokens, the only fire-able stop condition is **length
based**. The scheduler in V1 finishes a request when any of these hit:

  - `len(output_token_ids) >= max_tokens` ← **the one that fires in
    the simulator**
  - `len(prompt_token_ids) + len(output_token_ids) >= max_model_len`
    ← fires if `max_tokens` is set extremely large
  - EOS token id in `sampled_token_ids` ← **never fires** (we never
    emit a real EOS placeholder)
  - Custom `stop_token_ids` in `SamplingParams` ← **never fires**
    (same reason)
  - Client cancel via `AsyncLLM.abort(request_id)` ← still works
    via the normal abort path

The simulator needs no special finish-detection logic — vLLM's
existing scheduler handles all of these given our `max_tokens`-bounded
placeholder output.

## 2.7 Post-step bookkeeping (handled by real vLLM code)

After the mock `execute_model` returns, vLLM's normal engine code
runs unchanged:

  - `num_computed_tokens` is advanced by the scheduler based on
    `num_scheduled_tokens[req]`.
  - Output processor appends `sampled_token_ids[i]` to the request's
    `_output_token_ids` list.
  - When `len(output_token_ids) >= max_tokens`, scheduler marks the
    request `FINISHED_STOPPED` and runs the normal "free request"
    path; KV blocks are freed automatically.

## 2.8 Async-scheduling is the default mode

The simulator runs every scheduler tick through vLLM's async-scheduling
path (`EngineCore.step_with_batch_queue()` at `v1/engine/core.py:421`),
not the simpler sync `step()`. This matches what production vLLM
servers do, exercises more realistic scheduler behavior (batch queue,
deferred sampling, prefill/decode pipelining), and forces the simulator
to keep the Future-returning paths working.

### Config switches required

  - `SchedulerConfig.async_scheduling = True`
    (defined at `config/scheduler.py:145`).
    **This single flag is sufficient** — setting it makes
    `Executor.max_concurrent_batches` return ≥2 automatically, which
    in turn makes `batch_queue_size ≥ 2`, allocates the batch queue
    (`core.py:189`), and routes through `step_with_batch_queue`
    (`core.py:211`). No need to override `max_concurrent_batches`
    separately. The per-executor formulas:
    ```python
    # UniProcExecutor (uniproc_executor.py:64)
    return 2 if self.scheduler_config.async_scheduling else 1

    # MultiprocExecutor (multiproc_executor.py:469)
    pp_size = self.parallel_config.pipeline_parallel_size
    return 2 if pp_size <= 1 and self.scheduler_config.async_scheduling else pp_size
    ```
    For PP > 1, `max_concurrent_batches = pp_size` is enforced
    regardless of `async_scheduling` — PP needs `pp_size` in-flight
    batches to fill the pipeline.
  - Executor class must report `supports_async_scheduling() == True`.
    `UniProcExecutor.supports_async_scheduling()` already returns
    `True` (uniproc_executor.py:140) — keep that intact when subclassing.
  - vLLM's auto-detect at `config/vllm.py:786-788` defaults
    `async_scheduling` to `True` already for any compatible executor;
    setting it explicitly just makes the intent visible in the
    simulator config.

### Empty-batch handling in execute_model

The two-stage mock (execute_model→None, sample_tokens→ModelRunnerOutput)
has a SUBTLE failure mode: when the scheduler returns an empty
`SchedulerOutput` (`total_num_scheduled_tokens == 0`, e.g. during a
batch-queue drain), `step_with_batch_queue` (`core.py:457`) takes the
`not model_executed` branch and uses `exec_future` directly without
calling `sample_tokens`:

```python
if self.is_pooling_model or not model_executed:
    future = cast(Future[ModelRunnerOutput], exec_future)
```

Then `future.result()` is `None` (because the mock returned None to
defer to sample_tokens) → triggers `RuntimeError("unexpected error")`
at `core.py:504`. Surfaced as HTTP 500 + `EngineDeadError` in the
HTTP server path.

**Fix in the mock**: return a fully-formed (empty) `ModelRunnerOutput`
when `total_num_scheduled_tokens == 0`, NOT None:

```python
def mock_execute_model(self, scheduler_output):
    _capture(scheduler_output)
    if scheduler_output.total_num_scheduled_tokens == 0:
        return _build_modelrunner_output(scheduler_output)  # empty req list
    self.model_runner._sim_pending_so = scheduler_output
    return None
```

### Driver entry point: use `engine.step_fn()`, NOT `engine.step()`

Critical gotcha surfaced during the PoC build: **`EngineCore.step()`
at `core.py:380` is NOT the async-sched entry point**. It has its
own inline `execute_model → result → sample_tokens-if-None` logic
that bypasses the batch queue entirely. The async-sched / batch-queue
path lives in `EngineCore.step_with_batch_queue()` and is selected
via `self.step_fn` (assigned at `core.py:210-212`).

`EngineCoreProc.run_busy_loop` (production engine process) correctly
uses `self.step_fn()` (`core.py:1181`). When driving the engine
directly from a script — as the simulator does — you must do the
same:

```python
# WRONG: bypasses async-sched entirely; sample_tokens never fires
for _ in range(n):
    engine.step()

# RIGHT: routes through step_with_batch_queue when async_scheduling=True
for _ in range(n):
    engine.step_fn()
```

Loop exit needs to account for the batch queue too:

```python
while True:
    engine.step_fn()
    if (engine.scheduler.get_num_unfinished_requests() == 0
            and (engine.batch_queue is None or len(engine.batch_queue) == 0)):
        break
```

### What "next-step preparation" gets us at PP=1

With `max_concurrent_batches = 2` (the value forced by the flag
above), the engine can have **two batches in flight at any moment**
even when PP=1:

  - Batch N is executing / being sampled (Future not yet resolved
    from the engine's perspective).
  - Batch N+1 is being prepared: scheduler runs, picks new requests,
    allocates KV blocks, builds the input batch.

This exercises the full async-sched code path — batch queue
fill/drain, deferred sampling, `pending_structured_output_tokens`
handling, prefill/decode pipelining decisions — regardless of PP
size. In the simulator the "execution" is the mock returning an
already-done Future, so there's no real overlap, but the scheduler
LOGIC runs through every branch.

### `non_block` / Future handling in `collective_rpc`

When the engine calls `executor.execute_model(scheduler_output,
non_block=True)`, `UniProcExecutor` passes `non_block=True` through
to `collective_rpc` and expects a **`Future[ModelRunnerOutput | None]`**
in return. The same for `sample_tokens`. If the in-process
`collective_rpc` returns the raw result (not a Future),
`step_with_batch_queue` crashes when it calls `.done()` / `.result()`
on the value.

**Good news**: `UniProcExecutor.collective_rpc`
(`uniproc_executor.py:67-101`) ALREADY handles all of this — it
honors `non_block`, `single_value`, and unwraps `AsyncModelRunnerOutput`
via `.get_output()` / the async output thread. If the simulator
subclasses `UniProcExecutor` and only swaps how `run_method` is
dispatched (e.g. by overriding `self.driver_worker` to be a
rank-table dispatcher), the entire non_block contract is preserved
for free.

If you DO override `collective_rpc` directly, you MUST replicate
ALL of these contracts — partial reproduction will silently break
async-sched in non-obvious ways:

```python
import concurrent.futures
from vllm.v1.outputs import AsyncModelRunnerOutput

class InProcessExecutor(UniProcExecutor):
    def collective_rpc(self, method, *, args=(), kwargs=None,
                       non_block=False, single_value=False, **_):
        kwargs = kwargs or {}
        per_rank_results = self._dispatch_in_process(method, args, kwargs)
        # PP-bcast write happens INSIDE the workers' sample_tokens
        # (real vLLM does this too) — see §"Cross-rank metadata flow"
        result = (per_rank_results[self._output_rank()]
                  if single_value else per_rank_results)

        if not non_block:
            return result

        # Mirror UniProcExecutor's async path
        fut = concurrent.futures.Future()
        if isinstance(result, AsyncModelRunnerOutput):
            result = result.get_output()
        fut.set_result(result)
        return fut
```

The contract surface (`non_block`, `single_value`,
`AsyncModelRunnerOutput` unwrap, output-rank selection in PP) is
what `Executor.execute_model` / `sample_tokens` rely on. Skip any
of them and the corresponding code path quietly hands None or a
list-shaped result to a caller that expects the other.

### Mock execute_model / sample_tokens semantics under async-sched

Async-sched splits one forward pass into TWO calls:

  1. `execute_model(scheduler_output, non_block=True)` → returns
     `Future[None]` (no sampling yet). Sets
     `GPUModelRunner.execute_model_state` to signal "intermediate
     result waiting for sampling".
  2. `sample_tokens(grammar_output, non_block=True)` → returns
     `Future[ModelRunnerOutput]` with the real sampled tokens. Clears
     `execute_model_state`.

The mock MUST implement both:

  - Patched `Worker.execute_model` / `GPUModelRunner.execute_model`:
    return `None`, set `self.execute_model_state` to a marker holding
    whatever metadata the mock `sample_tokens` will need (the
    `scheduler_output`, the rank context, etc.).
  - Patched `Worker.sample_tokens` / `GPUModelRunner.sample_tokens`:
    read `execute_model_state`, produce the full `ModelRunnerOutput`
    per §2.4, clear the state.

Real vLLM enforces this with the runtime check:
```python
# v1/worker/gpu_model_runner.py:3770
if self.execute_model_state is not None:
    raise RuntimeError("State error: sample_tokens() must be called "
                       "after execute_model() returns None.")
```
The mock should respect the same invariant — set it in execute_model,
clear it in sample_tokens. Don't skip the two-stage pattern.

### What "async" actually means in the simulator

Because every virtual worker is in the same Python process and
`collective_rpc` is serial, the Futures are already-done when returned.
The simulator has **no real concurrency** — but the engine's
async-sched LOGIC (batch queue fill, deferred sampling, prefill/decode
pipelining decisions) still runs through every branch correctly. For
performance projection we don't need real parallelism — we have the
measured per-stage costs from the sampling campaigns to add up
afterwards.

### 2.8b The mock's token-production contract (prefill chunk vs decode)

**THIS IS THE #1 SILENT-HANG BUG.** The mock in `_build_modelrunner_output`
must return, for each scheduled request, a sampled-token list that
matches EXACTLY what the async scheduler's placeholder accounting
expects. Both mismatched directions break the engine silently — no
crash, no error line, just a request that never finishes and a client
that blocks on `.read()` forever until wall-time kills the job.

The rule the mock must mirror is vLLM's own `is_prefill_chunk`
(`scheduler.py:989-992`), evaluated AFTER the step advances
`num_computed_tokens` by this step's scheduled count:

```
is_prefill_chunk = computed_after < num_tokens + num_output_placeholders
                 = computed_after < prompt_len + (O + PH)
```

  - **Prefill chunk** (`computed_after < prompt_len + O + PH`) → the mock
    MUST return `[]` (empty). The parent `Scheduler` documents this:
    *"if a request is still being prefilled, we expect the model runner
    to return empty token ids for the request."*
  - **Decode / prompt-completing step** (`computed_after >= …`) → the
    mock MUST return `[42]` (one placeholder token).

Why each mismatch is fatal:

  - **`[]` on a placeholder step** (e.g. the prompt-completing prefill).
    `AsyncScheduler._update_after_schedule` added a placeholder for that
    step, but the mock produced no token to consume it → the placeholder
    counter (`num_output_placeholders`) never drains. That inflated
    counter makes the async skip-branch
    (`scheduler.py:395`, `C + 2 - PH >= prompt + max_tokens`) fire ONE
    STEP EARLY → the last decode step is never scheduled → the request
    stalls at `O = max_tokens - 1` forever → `check_stop` never fires →
    no `finish_reason` → the API server never closes the stream → the
    client hangs. Observed signature in traces:
    `check_stop O=255/256 PH=2 → stopped=False` looping forever.
  - **`[42]` on a prefill-chunk step** (e.g. re-prefill of a preempted
    request, where `computed_after < prompt + O`). Over-decrements the
    placeholder counter → trips
    `assert request.num_output_placeholders >= 0`
    (`async_scheduler.py:53`) → EngineCore fatal crash. This is the
    variant that killed the long-prompt + KV-pressure runs.

Implementing the check without any GPU/worker state — every term is in
`scheduler_output`:

  - **new request**: `O = PH = 0`, `prompt_len = len(prompt_token_ids)`,
    `computed_after = num_computed_tokens + n_new`.
    → token iff `num_computed_tokens + n_new >= prompt_len`.
  - **cached request**: `CachedRequestData.num_output_tokens[i]` is
    populated by vLLM as `(num_output_tokens + num_output_placeholders)`
    — exactly the `(O + PH)` term; `num_computed_tokens[i]` is the
    pre-advance count.
    → token iff
    `num_computed_tokens[i] + n_new >= prompt_len + num_output_tokens[i]`.

Cache `prompt_len` when a request first appears as a `NewRequestData` so
cached-request steps can look it up. This single formula is also
preemption-safe: it correctly returns `[]` during re-prefill.

**Do not simplify this to "`computed_before >= prompt_len`"** (an
earlier, wrong version). That ignores the `(O + PH)` term and produces a
token on the prompt-completing prefill chunk — the exact `[]`-vs-`[42]`
inversion described above.

---

# Point 3 — Capture each rank's per-step forward information

## 3.1 Package the per-step forward info into one record, expose it

For every `(rank, step)` pair the simulator builds — or has on hand —
a complete description of the forward call. Rather than have each
downstream consumer re-extract these fields from `scheduler_output` /
`forward_context` / `self.vllm_config` / etc., **package them once
into a single dataclass and expose it** so any consumer (CSV writer,
cost model, replay tool, debugger) can read a uniform object.

The record carries fields from TWO scopes (because that matches how
vLLM organizes the data):
  - **Per DP-group fields**: same value for all (TP × PP) ranks within
    a DP group on a given step — sourced from the shared
    `SchedulerOutput` (num_reqs, num_scheduled_tokens, finished_req_ids,
    etc.).
  - **Per-rank fields**: differ between ranks of the same DP group —
    sourced from the rank's `ForwardContext`, attn_metadata, KV state,
    MoE routing helpers.

The dataclass holds both; consumers can group by DP group or by rank
as needed.

Suggested dataclass (sketch — adapt names as needed):

```python
@dataclass
class ForwardStepInfo:
    # Identity
    rank_id: int                          # global rank
    dp_rank: int
    tp_rank: int
    pp_rank: int
    ep_rank: int
    step: int                             # monotonic per rank
    timestamp_ns: int                     # synthetic wall clock

    # Batch shape (from SchedulerOutput)
    num_reqs: int
    num_scheduled_tokens: dict[str, int]  # req_id -> tokens this step
    total_num_scheduled_tokens: int
    prefill_req_ids: list[str]            # subset still doing prefill
    decode_req_ids: list[str]             # subset doing decode
    # (a batch can contain BOTH simultaneously — chunked prefill,
    # continuous batching; never use a single is_prefill bool)
    req_ids: list[str]                    # full batch order
    finished_req_ids: set[str]

    # Attention metadata (shapes only — no tensors)
    seqlens_q: list[int]
    seqused_k: list[int]
    block_table_shape: tuple[int, int]
    slot_mapping_len: int
    num_actual_tokens: int

    # KV state at this tick
    num_blocks_used: int
    num_free_blocks: int
    block_ids_in_use: list[int]           # optional; can be heavy

    # MoE routing (optional, only when applicable)
    # For EP=N: each rank holds num_experts // N experts. The simulator
    # config supplies the rank → expert-id mapping; record the local
    # slice + per-token routing seen this step.
    local_experts: int | None = None      # count of experts on this rank
    local_expert_ids: list[int] | None = None  # which expert indices
    inter_per_expert: int | None = None
    top_k: int | None = None              # experts activated per token
    routed_tokens_per_expert: dict[int, int] | None = None
                                          # local_expert_id -> token count

    # Synthetic cost (optional, filled by cost-model hook)
    fwd_time_us: float | None = None
    fwd_energy_uj: float | None = None
```

Where the data comes from (so the mock can populate this struct
without re-implementing anything):

  - Positional args: `scheduler_output`, `intermediate_tensors`.
  - `self` on the patched `Worker` / `GPUModelRunner`
    (`self.vllm_config`, `self.kv_cache_config`, `self.input_batch`, …).
  - `vllm.forward_context.get_forward_context()`
    (`forward_context.py:250`) for the active `ForwardContext` and
    `attn_metadata`.
  - The simulator's per-rank state object (current rank context,
    KVCacheManager view, MoE-routing helpers attached at startup).

## 3.2 Expose the record stream for downstream consumers

The mock execute_model builds a `ForwardStepInfo` and pushes it to a
**publish point** the simulator owns. Consumers subscribe / read from
this point — no consumer needs to know how vLLM internals are laid out.

Suggested publish mechanisms (pick one or combine):

  - **Callback / hook**: simulator config takes a list of
    `on_step(info: ForwardStepInfo) -> None` callbacks; the mock
    invokes each after the forward.
  - **Queue**: simulator exposes `step_records: queue.Queue[ForwardStepInfo]`;
    consumers pull from it (CSV writer, live dashboard, cost
    accumulator).
  - **In-memory log**: simulator keeps a `list[ForwardStepInfo]` per
    rank, available via `simulator.get_records(rank=...)` once the
    run completes (useful for tests and replay). Use a bounded ring
    buffer or spill-to-disk option for long runs — at ~1 record per
    step per rank, multi-hour runs accumulate millions of rows.

Built-in consumers shipped with the simulator:

  - **CSV writer**: serializes each `ForwardStepInfo` to the row schema
    expected by the existing decoder at
    `profiling/online_server/.../step_profiler_decoder.py`. One file
    per rank, matching the real-server folder layout
    (`{run_id}/{dp_rank}/{global_rank}_part1.csv`).
  - **Cost-model accumulator** (optional): reads a lookup table of
    measured op costs keyed by `(operator, shape, distributed-config)`
    from `sampling/communication/...` and `sampling/runtime_sampling/...`,
    fills `fwd_time_us` / `fwd_energy_uj`, and aggregates per-rank /
    per-step / per-request totals.

The simulator does NOT install the real-server `step_profiler` module
on top of itself — the mock already runs at the same patch point with
better access to all the data. Packaging it into `ForwardStepInfo` and
publishing it is strictly cleaner.

## 3.3 Capture in the executor — once per step, BEFORE any rank's mock fwd

Originally `mock_execute_model` did double duty: keep the loop alive
(Points 1+2) AND record per-step info (Point 3). Cleaner separation
came from the realization that the executor's `collective_rpc` already
sees everything needed for capture, BEFORE any rank's mock fires:

  - `SchedulerOutput` (shared across the DP group) — `args[0]`
  - Rank table — `self.workers` indices + `self._rank_coords(r)`
  - `vllm_config` — `self.vllm_config`

So the per-step lifecycle inside `InProcessExecutor.collective_rpc`
becomes:

```
collective_rpc("execute_model", args=(scheduler_output,)) enters
  │
  ├─ pre-compute all_rank_views  →  patches.CURRENT_STEP_VIEWS
  │                                 (one dict per rank: TP-sharded
  │                                  kv_heads, PP layer range, EP
  │                                  expert slice, batch counts, …)
  │
  ├─ performance_estimation(scheduler_output, all_rank_views,
  │                         vllm_config)
  │                                 ← §3.2 cost-model hook fires HERE,
  │                                 once per step, with full per-rank
  │                                 visibility. Stub today; returns
  │                                 patches.CURRENT_STEP_COSTS dict
  │                                 (per-rank fwd_time_us / fwd_energy_uj)
  │                                 when the lookup table is wired in.
  │
  ├─ EMIT per-rank step records  ← capture happens here, one shot,
  │                                 all ranks visible at once
  │
  ├─ for rank in workers:
  │     set_rank_context(rank)
  │     mock_execute_model(...)  ← mock = pure no-op (Points 1+2 only)
  │
  └─ aggregate per_rank_results + return
```

### Why this is cleaner

| Aspect | Capture inside mock | Capture in collective_rpc (this design) |
|---|---|---|
| When | N times per step (one per rank's mock call) | Once per step, before any mock runs |
| Visibility | Each call has only its own rank in scope (peers via shared dict) | All ranks visible together at one site |
| Mock fwd's job | Mixed — disable compute, keep loop alive, AND record | Pure — Points 1+2 only |
| Coupling | Mock knows `ForwardStepInfo` / `_RANK_CTX` | Mock is a no-op; executor owns recording |
| Cost-model hook fires when | After (or interleaved with) mock invocations | Once before, with whole-step view |

### `compute_rank_view` — pure function of `(rank_coords, scheduler_output, vllm_config)`

Because the simulator is metadata-only, EVERY per-rank field is
derivable from this triple — no real per-rank state needed. Fields
exposed today:

  - `num_reqs`, `num_scheduled_tokens_total`, `num_scheduled_tokens_per_req`
    (shared across DP group; replicated on each rank's view for
    convenience)
  - `tp_kv_heads` — `num_key_value_heads // tp`
  - `tp_hidden` — `hidden_size // tp`
  - `pp_layer_range` — `(start_layer, end_layer)` for this PP rank
    (PP-last absorbs remainder)
  - `pp_owns_n_layers`
  - `local_experts` — `num_experts // ep_world` (MoE-only)

Add fields here as the cost model needs them; no other code changes.

### Module-level globals exposed by the executor

| Name | Type | Lifecycle |
|---|---|---|
| `patches.CURRENT_STEP_VIEWS` | `dict[rank, view_dict] \| None` | Populated by `collective_rpc` at start of every `execute_model` / `sample_tokens` step; `None` between steps and during non-fwd calls |
| `patches.CURRENT_STEP_COSTS` | `dict[rank, {fwd_time_us, fwd_energy_uj}] \| None` | Populated by `performance_estimation()`; same lifecycle as `CURRENT_STEP_VIEWS`. `None` until the cost-model accumulator is implemented. |

The mock can still read these (they're set BEFORE the worker loop), but
nothing inside the mock has to do so — recording is the executor's job.

### `performance_estimation()` — the placeholder

Signature (in [simulator/inprocess_executor.py](simulator/inprocess_executor.py)):

```python
def performance_estimation(
    scheduler_output,
    all_rank_views: dict[int, dict],
    vllm_config,
) -> dict | None:
    # TODO: look up measured op costs from
    # sampling/communication/... and sampling/runtime_sampling/...
    # keyed by (operator, shape, distributed-config).
    # Return {rank: {'fwd_time_us': ..., 'fwd_energy_uj': ...}, ...}
    return None
```

Future cost-model work plugs in here; the call site, hook order, and
data flow are already in place — only the body needs filling.

---

## Execution model (cross-cutting)

The simulator runs in ONE Python process. To mimic a real
DP × TP × PP × EP deployment, mirror vLLM's actual rank topology:

  - One **virtual EngineCore + scheduler + KVCacheManager** per DP
    group (`dp` total). Each owns ITS OWN
    `vllm.v1.core.sched.scheduler.Scheduler` instance, request set,
    KV-block pool, and step counter — vLLM's real scheduler code
    runs here unchanged.
  - One **virtual worker per (tp × pp)** under each virtual EngineCore
    — the rank table for that DP group. Each virtual worker has its
    own `ForwardContext` template, KV layout view, and MoE-routing
    helpers.
  - Configurable from a single config: `dp`, `tp`, `pp`, `ep`, plus
    per-rank node placement if needed for cost modelling.

### Cross-rank metadata flow — match what real vLLM does

Real vLLM (verified in v0.19 source) does NOT build per-rank
SchedulerOutputs. The mechanism is:

| Boundary | Real vLLM | Simulator equivalent |
|---|---|---|
| EngineCore → workers in one DP group | One `SchedulerOutput` broadcast via `MultiprocExecutor.collective_rpc()` (`v1/executor/multiproc_executor.py:296`) using a shared-memory `rpc_broadcast_mq` | Same `SchedulerOutput` object passed serially to each virtual worker's mock execute_model — no copying, no IPC |
| TP ranks within a stage | All see the same `SchedulerOutput`; TP-sharded weights differ; intra-step all-reduces reconcile partials | All workers read the same `SchedulerOutput`; TP partitioning expressed only in per-rank `ForwardContext` / weight-shape metadata |
| PP ranks within a DP group | Same `SchedulerOutput`; activations passed via `pp_send/recv`; **sampled token IDs broadcast last → all** via `_pp_broadcast_prev_sampled_token_ids` (defined at `gpu_model_runner.py:4357`, called at `:4178`) and `_pp_receive_prev_sampled_token_ids_to_input_batch` (defined at `:4371`, called at `:4131`). Both calls happen INSIDE `sample_tokens`, not in a separate executor step. | The PP-last virtual worker writes its `sampled_token_ids` into the other PP virtual workers' `input_batch.prev_sampled_token_ids` directly — no real NCCL bcast, but the bookkeeping happens. Either patch the two bcast methods to do an in-process write, or let the mock `sample_tokens` do it as part of its body. |
| DP groups | Each has its own EngineCore in a separate process; coordinate only via DPLB / wave_id barriers | Each DP group is a separate scheduler object in the same Python process; advance them in lock-step (or independently, depending on async-DP config) per the same wave_id rules |

### Layer boundaries (where the process, engine, and rank splits happen)

The simulator emulates a vertical stack of five distinct layers. Knowing
**which layer runs in which process**, and **where the boundaries sit**,
determines what state any given piece of code can see without out-of-band
plumbing. Getting this wrong is the #1 source of confusion when adding
cross-DP visibility, per-step logging hooks, or new patches.

```
╔══════════════════════════════════════════════════════════════════════╗
║  Layer 5:  Client                                                    ║
║            HTTP POST /v1/completions (many concurrent clients)       ║
╚══════════════════════════════════════════════════════════════════════╝
                                │  HTTP
                                ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Layer 4:  APIServer  (ONE process — same process for all clients)   │
│                                                                      │
│    ├── AsyncLLM              (async_llm.py)                          │
│    ├── DPLBAsyncMPClient     (core_client.py:1304)                   │
│    │     → routes each request to a DP slot at arrival time          │
│    ├── DPCoordinator         (coordinator.py:23)                     │
│    │     → publishes engines_running / has_finished_requests flags   │
│    │       across DP engines via ZMQ                                 │
│    └── CoreEngine × N        (utils.py:45; N = data_parallel_size)   │
│          → each holds a ZMQ socket + a multiprocessing.Process       │
│            handle for one EngineCore subprocess                      │
└──────────────────────────────────────────────────────────────────────┘
        │  ZMQ / pipe (AddRequest, EngineCoreOutputs, sync flags)
────────┼──────────  Process boundary — one per DP  ────────────────────
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Layer 3:  EngineCore_DP{i}  (SEPARATE Python process, own PID)      │
│                                                                      │
│    ├── Scheduler_DP{i}       (v1/core/sched/scheduler.py)            │
│    │     → owns THIS DP's request queue, KV blocks, and priorities   │
│    │     → produces THIS DP's SchedulerOutput at every busy-loop     │
│    │       tick; sees only its own local state                       │
│    ├── run_busy_loop()       (core.py:1712)                          │
│    │     → schedule → execute_model or execute_dummy_batch           │
│    │     → all-reduce has_finished_requests (only cross-DP sync)     │
│    └── InProcessExecutor     (simulator/inprocess_executor.py)       │
│          → owns tp_size × pp_size virtual worker objects             │
│          → collective_rpc is where the TP × PP fan-out lives         │
└──────────────────────────────────────────────────────────────────────┘
        │  in-process call (no serialization)
                In-engine boundary — TP × PP fan-out
        ▼
┌──────────────────────────────────────────────────────────────────────┐
│  Layer 2:  Virtual workers × (tp × pp)  (SAME process as EngineCore) │
│                                                                      │
│    Each is one WorkerWrapperBase instance; all see the SAME          │
│    SchedulerOutput, differ only in rank context (tp_rank/pp_rank)    │
│    and — in a real deployment — the sharded weights they'd hold.     │
└──────────────────────────────────────────────────────────────────────┘
        │  mock (patches.py replaces the real forward)
        ▼
╔══════════════════════════════════════════════════════════════════════╗
║  Layer 1:  Simulated forward  (patches.py: mock_execute_model /      ║
║             mock_sample_tokens; returns [42] tokens, no GPU work)    ║
╚══════════════════════════════════════════════════════════════════════╝
```

**What each boundary lets through:**

| Boundary | Direction | Payload |
|---|---|---|
| Client → APIServer | request-side | HTTP request bodies |
| APIServer → EngineCore_DP{i} | ZMQ | `AddRequest` messages |
| EngineCore_DP{i} → APIServer | ZMQ | `EngineCoreOutputs` |
| APIServer ↔ APIServer's DPCoordinator | in-process | pub/sub of `engines_running`, `wave_id` |
| EngineCore_DP{i} ↔ EngineCore_DP{j} | via APIServer's coordinator | `has_finished_requests` all-reduce, DP-EP tensors |
| EngineCore_DP{i} → InProcessExecutor | in-process function call | `execute_model(SchedulerOutput)` |
| InProcessExecutor → virtual worker | in-process, wrapped in rank context | Same `SchedulerOutput` (TP × PP fan-out) |
| virtual worker → mock forward | patched call | Handled by `patches.mock_execute_model` / `mock_sample_tokens` |

**Consequences for any new code / hook:**

  - **Anything before Layer 3 (in Layer 4/5)** has cross-DP visibility for
    free but no `SchedulerOutput` visibility.
  - **Anything inside Layer 3** has this DP's `SchedulerOutput` but zero
    knowledge of what any other DP engine is doing at the same instant.
    Cross-DP visibility requires out-of-band signaling (our Way 1 sync
    channel, `simulator/dp_state.py`) OR piggybacking on vLLM's
    `coordinate_batch_across_dp` (Way 2, un-stubbing the collectives
    used inside it).
  - **Anything inside Layer 2** additionally sees only its own rank
    context; the "world" is bounded by this DP engine's TP × PP subset.
  - **Anything inside Layer 1** must return an object with the right
    schema for the vLLM scheduler to consume; no wall-clock or profiler
    work belongs here.

The "one simulated step per DP engine" hook (rank-view logging,
`performance_estimation`, per-step wall-clock delay) belongs at
**Layer 3, right at the top of `execute_model`, before the TP fan-out**.
That is the highest layer where `SchedulerOutput` is available *and* the
lowest layer where the notion of a "forward pass" exists.

### Where `execute_model` sits: DP vs TP distribution timing

`execute_model` runs **once per (DP engine, step) — *before* the TP fan-out**,
and then the same call is dispatched inline to every TP × PP rank inside.
There are two entirely different "distributions" happening at two different
times; conflating them causes wrong assumptions about what info is visible
where.

**DP distribution — at request-arrival time (not per step):**

```
Client → APIServer → DPLBAsyncMPClient.pick_engine(load, in_flight)
        (in APIServer process; DP-LoadBalancer)
                     │
                     ▼
        ZMQ AddRequest to chosen DP{i}'s input queue
                     │
──────── DP process boundary ────────
                     ▼
        EngineCore_DP{i}._process_input_queue()
                     ▼
        Scheduler_DP{i}.add_request(req)   ← lives here from now on
```

Once a request lands in DP{i}'s queue, only DP{i}'s scheduler ever touches
it. There is no per-step re-routing across DPs.

**TP distribution — inside `execute_model` (every step):**

```
EngineCore_DP{i} busy loop:
    Scheduler_DP{i}.schedule() → SchedulerOutput
                 │
                 ▼
    model_executor.execute_model(SO)          ← CALLED ONCE per (DP engine, step)
                 │
                 ▼
    InProcessExecutor.collective_rpc("execute_model", args=(SO,))
                 │
                 ▼ SAME SO handed to every TP × PP rank
    for rank in range(len(workers)):          ← TP × PP fan-out lives here
        set_rank_context(**rank_coords(rank))
        run_method(worker[rank], "execute_model", args)
```

Key facts to keep in the model of the system:

  - The **outer loop inside `collective_rpc`** IS the TP × PP fan-out. Each
    virtual worker sees the **same** `SchedulerOutput`. TP doesn't split
    the batch; it splits the **model** (each TP rank owns its shard of
    layer weights; intra-step all-reduces reconcile partial results).
  - `execute_model` is therefore the natural "one simulated step per DP
    engine" boundary. Anything that logically belongs to the world of that
    DP engine's step (rank-view materialization, per-step cost model
    lookup, wall-clock delay) fires here, ONCE, *before* the worker loop
    runs. Anything per-rank inside that step happens inside the loop.
  - This DP engine has **no local visibility of what the other DP engine
    is doing this step** — its `scheduler_output` is entirely local.
    Cross-DP visibility requires either (a) our own sync channel
    (`simulator/dp_state.py`) or (b) piggybacking on vLLM's
    `coordinate_batch_across_dp` primitive from `dp_utils.py:165`.
    Neither of those runs inside the TP fan-out.

**Table: which layer sees what**

| Layer | Called | Sees `SchedulerOutput`? | Cross-DP visibility? |
|---|---|---|---|
| Client / APIServer | Continuously | ❌ (only requests / outputs) | ✅ (routes across DPs) |
| DPLB / DPCoordinator | Per request / per barrier | ❌ | ✅ (load counts, engines_running) |
| `Scheduler.schedule()` (per DP) | Once per busy-loop tick | Produces it | ❌ (own request pool only) |
| `execute_model` (per DP) | Once per real step | ✅ (this DP's) | ❌ (only via `coordinate_batch_across_dp`) |
| Virtual worker `execute_model` | Once per TP × PP rank per step | ✅ (same object) | ❌ |
| MoE all-to-all | Inside forward | ✅ (via `DPMetadata`) | ✅ (world token vector) |

**Consequence for the simulator's step hook (`performance_estimation`):**
it lives at the (DP engine, step) boundary — one instance of it per DP
engine per real forward. Because it belongs to that boundary, it can
usefully be moved out of `InProcessExecutor.collective_rpc` into a
world-scoped module (e.g. `simulator/dp_state.py`) that also handles the
cross-DP publish/await/read, so the world state and the step hook live
next to each other. `InProcessExecutor` stays focused on RPC dispatch and
rank-context bookkeeping.

### Cross-DP synchronization (getting a world view per step)

**The problem.** Under DP > 1, vLLM spawns one `EngineCore` subprocess
per DP rank (separate PIDs, separate memory). Each has its own
`Scheduler`, request pool, KV cache, and step counter. A DP engine's
`SchedulerOutput` exists only inside its own process for the microsecond
between `schedule()` and `execute_model` — it never crosses the process
boundary. And because the simulator stubs all `torch.distributed`
collectives to no-ops (§2.2), vLLM's own cross-DP mechanisms
(`_has_global_unfinished_reqs` all-reduce, `coordinate_batch_across_dp`)
carry no real information. So by default **each DP runs fully
independently** — the only working cross-DP channel is the
`DPCoordinator`'s ZMQ pub/sub of `engines_running`.

If the per-step hook (`performance_estimation`) needs to see what ALL
DPs are doing this step — e.g. to record a world token total, or to
decide "skip the step only when the whole world is idle" — we must add
our own channel. Two designs:

  - **Way 1 — own sync channel (IMPLEMENTED).** At the top of
    `collective_rpc("execute_model", …)`, right after `schedule()` has
    produced the `SchedulerOutput` (a safe, side-effect-free intercept
    point), each DP publishes a distilled summary of its
    `SchedulerOutput`, waits for peers, then reads the world view. Rich
    payload (full per-req token counts, prompt lengths), no vLLM
    patching. `simulator/dp_state.py`.
  - **Way 2 — un-stub `coordinate_batch_across_dp`.** Replace the
    stubbed collective with a real cross-process implementation so
    `DPMetadata.num_tokens_across_dp` is populated. Matches production
    exactly and lines up with the `dp_coordinate_batch` cost table, but
    carries only the `int64[dp_size]` token-count vector, and the call
    fires per-rank inside `set_forward_context` (which the mock currently
    never reaches). Not implemented.

**Do NOT call `Scheduler.schedule()` twice to "peek."** It is stateful
(mutates `running`/`waiting`, allocates KV blocks, bumps placeholder
counters); a second call corrupts scheduler state. Intercept the ONE
`SchedulerOutput` already in flight instead.

**Way 1 transport — POSIX shared memory (`dp_state.py`).** A single
named segment `vllm_sim_<APIServer_ppid>` in `/dev/shm` (RAM disk, no
files on disk). Both DP subprocesses share the same parent (the
APIServer), so `os.getppid()` resolves to the same name in each.

Layout (fixed at creation):
```
┌── int64[dp_size]   pub[i]   = highest iteration DP i has PUBLISHED
├── int64[dp_size]   read[i]  = highest iteration DP i has FINISHED READING
└── bytes[dp_size][SLOT]  per-DP JSON payload, [4-byte length][JSON]
```

**Two-phase barrier** (single-counter is NOT enough — a fast DP would
overwrite its payload slot before a slow peer finishes reading it):

```
Phase A (publish):
  1. Wait until every peer's read[i] >= iteration - 1  (safe to overwrite)
  2. Write my payload; bump my pub[i] to iteration
  3. Wait until every peer's pub[i] >= iteration
Phase B (read):
  4. Read every peer's payload (guaranteed this iteration's data)
  5. Bump my read[i] to iteration  (releases peers to advance)
```

**Attach races that MUST be handled** (verified needed at dp_size=8):

  - Multiple DPs `create=True` simultaneously → one wins with `O_EXCL`,
    losers get `FileExistsError` → fall back to attach.
  - Attach in the window after a peer `shm_open`'d but before
    `ftruncate` → `mmap` raises `ValueError("cannot mmap an empty
    file")` → retry.
  - **Do NOT memset the segment after `create=True`.** POSIX
    `shm_open` + `ftruncate` already zero-inits; a memset races against
    peers who attached and wrote their counter in the gap, silently
    clobbering their writes. (This was the "each DP only sees its own
    counter" bug.)

Barrier latency measured ~40–150 µs steady state — negligible next to
the 178.5 ms simulated step delay. Cleanup: `atexit` + the APIServer
also registers `dp_state.cleanup`; SIGKILL (`scancel`) still leaks the
segment (harmless, node-local, next run gets a fresh PID-based name).

### Step driver

  - Each scheduler tick: each virtual EngineCore calls `Scheduler.schedule()`
    (real code) to produce ONE `SchedulerOutput`, then dispatches it
    serially to every (tp × pp) virtual worker in its DP group. The
    mock execute_model runs once per virtual worker with the **same**
    `SchedulerOutput` and the **per-rank** `ForwardContext` / state.
  - After all virtual workers in a DP group finish their forward, run
    the PP-bcast step (write `prev_sampled_token_ids` into non-last
    ranks' input batches).
  - DP groups can step independently OR in lock-step depending on the
    config — vLLM's wave_id / DPLB code already handles this; do not
    re-implement.

### What to patch at the executor layer

**Reuse vLLM's existing Executor classes** — do NOT write a custom
`FakeExecutor`. vLLM already has `UniProcExecutor`
(`v1/executor/uniproc_executor.py:26`) that handles the
sync / batch-queue / async-sched return contracts and the
`execute_model` / `sample_tokens` separation. Rewriting that logic
would duplicate vLLM's internals and drift over time.

**Drop the IPC transport, but keep the data-placement semantics it
implements.** The forward loop depends on certain data showing up in
certain places between scheduler ticks (SchedulerOutput at every
worker, sampled tokens at every non-last PP rank, etc.). The IPC
exists only to deliver that data across process boundaries — when
"workers" are objects in the same Python process, an attribute set
or list append achieves the same effect. But if we drop the IPC
AND fail to do the equivalent in-process write, the loop hangs.

Two-part requirement:

  - **DROP** (no longer needed in-process):
      - `MessageQueue`, `rpc_broadcast_mq`, the whole
        `MultiprocExecutor` worker-spawning layer, `collective_rpc`
        cross-process serialization, NCCL groups for the
        all_reduce/bcast paths we already stubbed in §2.2.
  - **KEEP / REPLACE in-process** (the loop will break otherwise):
      - Same `SchedulerOutput` reaches every virtual worker in the
        DP group → in-process dispatch with reference handoff.
      - PP-last virtual worker's sampled tokens reach every other
        PP rank's `input_batch.prev_sampled_token_ids` BEFORE the
        next scheduler tick → explicit in-process write after each
        round of forwards.
      - Per-rank ForwardContext / rank context is set correctly
        before each virtual worker's mock execute_model → wrap the
        loop in a context manager that swaps the simulator's
        current-rank pointer.
      - Any other "synchronization point" the real engine relies on
        (DP wave_id barriers, abort signal propagation, kv-connector
        callbacks) → either let vLLM's existing code drive it on the
        single shared scheduler, or stub it to complete immediately.

### Recommended approach

  - **Single rank (smoke testing, debugging)**: use `UniProcExecutor`
    unchanged. Patch the inner `Worker.execute_model` /
    `GPUModelRunner.execute_model` (already covered in §1.1). The
    executor's sync/async-sched/batch-queue return wrapping keeps
    working because we left it untouched.
  - **Multi-rank (DP/TP/PP/EP simulation)**: subclass
    `UniProcExecutor` (or `MultiprocExecutor`) and override ONLY
    `collective_rpc` to dispatch the call in-process across the
    rank table instead of through IPC. Keep `execute_model`,
    `sample_tokens`, `determine_available_memory`, etc.
    unchanged — they delegate to `collective_rpc` and therefore
    pick up the new dispatch automatically.
    ```python
    class InProcessExecutor(UniProcExecutor):
        def collective_rpc(self, method, ...):
            results = []
            for vw in self.virtual_workers:        # rank-table order
                set_current_rank_context(vw.rank_coords)
                results.append(getattr(vw, method)(...))
            self._pp_bcast_sampled_tokens(results) # after-forward sync
            return self._aggregate_per_rank(results)
    ```
  - The per-step record (`ForwardStepInfo`) is built and published
    inside the patched `Worker.execute_model` itself (§3.1, §3.2),
    not inside the executor — that way ALL execution paths
    (sync / batch-queue / async-sched) produce records uniformly.

This works because all virtual workers share the same Python address
space — passing the `SchedulerOutput` is just a reference handoff,
not a serialized broadcast. The data-placement writes (PP-bcast,
prev_sampled_token_ids, kv_connector outputs) become one-line
attribute assignments instead of IPC roundtrips, but they MUST still
happen in the same order they would in a real run. Otherwise the
loop hangs or deadlocks on the next tick.

This intentionally is NOT a single-rank-only simulation — the
scheduler / KVCacheManager decisions depend on the union of allocations
across (tp × pp) ranks of a DP group, and the simulator must surface
PP-bcast traffic if we want to capture it in the per-step records.

---

## Debugging playbook (server-side output tracing)

The failure mode that cost the most time — "engine runs, tokens flow,
but no request ever finishes and the client hangs" — is invisible in
normal logs. There is a set of runtime monkey-patches in `patches.py`
(`patch_output_path_tracing`, called from `apply_all`) that instrument
the whole engine→client output chain so a hang can be localized from one
`grep` of `sim_logs/sim-server_<TS>.log`. They are cheap (near-final /
1-in-100 sampling) and are intentionally LEFT ON.

Sensors, in engine→client order:

| Trace prefix | Patched symbol | Tells you |
|---|---|---|
| `[trace-eng] check_stop` | `scheduler.check_stop` | whether the finish decision fires at the max_tokens boundary, with `O/max_tokens/PH/status` |
| `[trace-eng] _update_request_with_output` | `AsyncScheduler._update_request_with_output` | what token list arrived (`in=[42]` vs `[]`), `stopped`, and `discard_latest_async_tokens` |
| `[trace-eng] _free_request` | `Scheduler._free_request` | every request removal + its terminal status (finish vs abort) |
| `[trace-eng] update_from_output` | `Scheduler.update_from_output` | `EngineCoreOutputs` produced, with `finish_reason`s |
| `[trace-eng] output-socket …/SEND` | `EngineCoreProc.process_output_sockets` | send thread started, and each dequeue→ZMQ send |
| `[trace-api] process_outputs` | `OutputProcessor.process_outputs` | APIServer received the finishes |
| `[dp_state]` | `dp_state._ensure_shm` / `publish_and_await` | shm attach (proves both DPs share a segment) + barrier timeouts |
| `[mock_out]` | `_build_modelrunner_output` | the mock's `sampled_token_ids` every ~50 batches |

Reading the chain: a break shows up as the last trace that fires. E.g.
`check_stop` looping at `O=255/256 PH=2 → stopped=False` with no
`_free_request` = the §2.8b placeholder bug (mock returned `[]` on a
placeholder step). `update_from_output` with finishes but no
`process_outputs` = ZMQ transport / asyncio starvation. All finishes
present but client still hangs = the last HTTP hop.

A fully healthy run shows, per request:
`check_stop … → stopped=True status=FINISHED_LENGTH_CAPPED` →
`_free_request … status=FINISHED_LENGTH_CAPPED` →
`process_outputs ← finished=[…]` → `POST /v1/completions 200`, ending in
`[run_simulator] server stopped` (auto-shutdown, not a wall-time kill).

---

## Non-goals

  - No real GPU initialisation, real CUDA kernels, or NCCL traffic.
  - No real tokenizer — placeholder `prompt_token_ids = list(range(N))`
    is enough; actual token content is never compared.
  - No support for runtime weight-loading correctness (`load_format=dummy`
    semantics implicitly).
  - No structured-output / grammar / speculative-decoding / multi-modal
    paths in the initial version. The scheduler short-circuits these
    cleanly when their feature flags are off.
  - No correctness validation against real model output. The simulator
    optimises for **timing / scheduling / energy fidelity**, not for
    "does the model say the right thing".
