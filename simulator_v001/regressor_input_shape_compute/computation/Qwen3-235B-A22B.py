'''
    Shape-compute module for Qwen/Qwen3-235B-A22B.

    Same architecture class (Qwen3MoeForCausalLM, Qwen3MoeAttention,
    Qwen3MoeSparseMoeBlock) as Qwen3-30B-A3B, so the shape-compute logic
    is identical — only the numeric dims differ at runtime via model_config.

    Architectural facts (from HF config.json / vllm/model_executor/models/qwen3_moe.py):
      - 94 transformer layers, hidden_size=4096, vocab=151,936
      - 64 query heads, 4 KV heads (GQA 16:1), head_dim=128 explicit
        (decoupled from hidden//heads = 64 → use model_config[8])
      - 128 experts/layer, top-k=8, moe_intermediate_size=1536
      - 4 RMSNorms per layer (input + q_norm + k_norm + post_attn) + 1 final
      - No μP scaling, no shared expert

    operator_name_list (matches YAML):
        [
            'prepare_inputs',
            'logitsProcessor',
            'token_sampler',
            'embedding',
            'layer_norm',     # input + post_attn RMSNorm  [T, hidden_dim]
            'q_norm',         # per-head Q RMSNorm         [T, q_h/tp, head_dim]
            'k_norm',         # per-head K RMSNorm         [T, kv_h/tp, head_dim]
            'QKVParallelLinear',
            'rotaryEmbedding',
            'attention',
            'rowParallelLinear',
            'moe_gate',
            'moe',
        ]

    distributed_config = [dp, pp, tp, ep]
    model_config = [hidden_dim, heads, kv_heads, experts, intermediate_size,
                    top_k, vocab_size, block_size, head_dim]
                   #  0          1      2         3        4
                   #  5      6           7           8 (head_dim, optional)
    inputs_shape = [num_tokens, num_reqs, total_kv_blocks]

    vocab_size is padded (nearest multiple of 64) from get_model_config().
'''


def _with_step_features(shapes, names, distributed_config, inputs_shape):
    """Every operator's output row includes the 4 STEP-level features:
    num_tokens (LOCAL batch), num_reqs, total_kv_blocks and
    global_total_tokens are ALWAYS the FIRST FOUR columns, followed
    by the operator's own remaining dims (no repeats). inputs_shape
    may be 3-dim (legacy: global falls back to dp * num_tokens) or
    4-dim (…, global_total_tokens)."""
    dp = distributed_config[0]
    g = (inputs_shape[3] if len(inputs_shape) > 3
         else dp * inputs_shape[0])
    step_names = ['num_tokens', 'num_reqs', 'total_kv_blocks',
                  'global_total_tokens']
    step_vals = [inputs_shape[0], inputs_shape[1], inputs_shape[2], g]
    d = dict(zip(names, shapes))
    rest = [n for n in names if n not in step_names]
    return step_vals + [d[n] for n in rest], step_names + rest


def _get_head_dim(model_config):
    """Prefer the explicit head_dim from model_config[8] (Qwen3 sets 128).
    Fall back to hidden_dim // heads for older callers."""
    if len(model_config) > 8 and model_config[8]:
        return model_config[8]
    return model_config[0] // model_config[1]


def prepare_inputs(distributed_config, model_config, inputs_shape):
    """_prepare_inputs: prepares input_ids, positions, slot_mapping on CPU"""
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    shapes = [num_tokens, num_reqs]
    names = ['num_tokens', 'num_reqs']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def logitsProcessor(distributed_config, model_config, inputs_shape):
    """nn.Module: LogitsProcessor - lm_head matmul"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, vocab_size = model_config[0], model_config[6]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    vocab_per_tp = vocab_size // tp
    shapes = [num_reqs, hidden_dim, vocab_per_tp]
    names = ['num_reqs', 'hidden_dim', 'vocab_per_tp']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def token_sampler(distributed_config, model_config, inputs_shape):
    """nn.Module: Sampler / TopKTopPSampler"""
    vocab_size = model_config[6]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    shapes = [num_reqs, vocab_size]
    names = ['num_reqs', 'vocab_size']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def embedding(distributed_config, model_config, inputs_shape):
    """nn.Module: VocabParallelEmbedding"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, vocab_size = model_config[0], model_config[6]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    vocab_per_tp = vocab_size // tp
    shapes = [num_tokens, hidden_dim, vocab_per_tp]
    names = ['num_tokens', 'hidden_dim', 'vocab_per_tp']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def layer_norm(distributed_config, model_config, inputs_shape):
    """nn.Module: RMSNorm - input_layernorm + post_attention_layernorm.
    Both have input shape [num_tokens, hidden_dim] in Qwen3.
    """
    hidden_dim = model_config[0]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    shapes = [num_tokens, hidden_dim]
    names = ['num_tokens', 'hidden_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def q_norm(distributed_config, model_config, inputs_shape):
    """nn.Module: RMSNorm — Qwen3 per-head Q normalization.
    Applied to Q after QKVParallelLinear, before RoPE.
    Per-rank shape: [num_tokens, num_q_heads/tp, head_dim].
    """
    dp, pp, tp, ep = distributed_config
    heads = model_config[1]
    head_dim = _get_head_dim(model_config)
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    q_heads_per_tp = max(1, heads // max(tp, 1))
    shapes = [num_tokens, q_heads_per_tp, head_dim]
    names = ['num_tokens', 'q_heads_per_tp', 'head_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def k_norm(distributed_config, model_config, inputs_shape):
    """nn.Module: RMSNorm — Qwen3 per-head K normalization.
    Applied to K after QKVParallelLinear, before RoPE.
    Per-rank shape: [num_tokens, num_kv_heads/tp, head_dim].
    """
    dp, pp, tp, ep = distributed_config
    kv_heads = model_config[2]
    head_dim = _get_head_dim(model_config)
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    kv_heads_per_tp = max(1, kv_heads // max(tp, 1))
    shapes = [num_tokens, kv_heads_per_tp, head_dim]
    names = ['num_tokens', 'kv_heads_per_tp', 'head_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def QKVParallelLinear(distributed_config, model_config, inputs_shape):
    """nn.Module: QKVParallelLinear - merged Q, K, V projection.

    For Qwen3-235B-A22B: hidden=4096, heads=64, kv_heads=4, head_dim=128.
    Per-rank output at TP=4: (64/4 + 2*4/4)*128 = (16 + 2)*128 = 2304.
    """
    dp, pp, tp, ep = distributed_config
    hidden_dim, heads, kv_heads = model_config[0], model_config[1], model_config[2]
    head_dim = _get_head_dim(model_config)
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    q_out = (heads // tp) * head_dim
    kv_out = 2 * (kv_heads // tp) * head_dim
    qkv_output_dim = q_out + kv_out

    shapes = [num_tokens, hidden_dim, qkv_output_dim]
    names = ['num_tokens', 'hidden_dim', 'qkv_output_dim_per_tp']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def rotaryEmbedding(distributed_config, model_config, inputs_shape):
    """nn.Module: RotaryEmbedding - RoPE applied to Q and K"""
    dp, pp, tp, ep = distributed_config
    heads, kv_heads = model_config[1], model_config[2]
    head_dim = _get_head_dim(model_config)
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    num_q_heads_per_tp = heads // tp
    num_kv_heads_per_tp = kv_heads // tp

    shapes = [num_tokens, num_q_heads_per_tp, num_kv_heads_per_tp, head_dim]
    names = ['num_tokens', 'num_q_heads_per_tp', 'num_kv_heads_per_tp', 'head_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def attention(distributed_config, model_config, inputs_shape):
    """nn.Module: Attention - FlashAttention with paged KV cache"""
    dp, pp, tp, ep = distributed_config
    heads, kv_heads, block_size = model_config[1], model_config[2], model_config[7]
    head_dim = _get_head_dim(model_config)
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    num_q_heads_per_tp = heads // tp
    num_kv_heads_per_tp = kv_heads // tp

    shapes = [num_tokens, num_reqs, num_q_heads_per_tp, num_kv_heads_per_tp,
              head_dim, total_kv_blocks, block_size]
    names = ['num_tokens', 'num_reqs', 'num_q_heads_per_tp',
             'num_kv_heads_per_tp', 'head_dim', 'total_kv_blocks', 'block_size']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def rowParallelLinear(distributed_config, model_config, inputs_shape):
    """nn.Module: RowParallelLinear - attention o_proj.

    For Qwen3-235B-A22B at TP=4: input dim per rank = (64/4)*128 = 2048
    (equals hidden_dim here, but only by coincidence — the formula is
    heads/tp * head_dim, NOT hidden_dim/tp).
    """
    dp, pp, tp, ep = distributed_config
    hidden_dim, heads = model_config[0], model_config[1]
    head_dim = _get_head_dim(model_config)
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    input_dim_per_tp = (heads // tp) * head_dim
    shapes = [num_tokens, input_dim_per_tp, hidden_dim]
    names = ['num_tokens', 'input_dim_per_tp', 'hidden_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def moe_gate(distributed_config, model_config, inputs_shape):
    """nn.Module: ReplicatedLinear - MoE router (128-way, not TP-sharded)"""
    hidden_dim, experts = model_config[0], model_config[3]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    shapes = [num_tokens, hidden_dim, experts]
    names = ['num_tokens', 'hidden_dim', 'num_experts']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def moe(distributed_config, model_config, inputs_shape):
    """nn.Module: SharedFusedMoE - top-8 expert computation with SwiGLU.

    Qwen3-235B-A22B specifics: experts=128, top_k=8, moe_intermediate_size=1536.
    EP off: all 128 experts on every rank, intermediate TP-sharded
      → inter_per_expert = 1536/tp.
    EP on:  128 experts split across (tp*dp) ranks, full intermediate per expert.
    """
    dp, pp, tp, ep = distributed_config
    hidden_dim = model_config[0]
    experts, intermediate_size, top_k = model_config[3], model_config[4], model_config[5]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    if ep:
        ep_size = tp * dp
        local_experts = experts // ep_size
        inter_per_expert = intermediate_size
    else:
        moe_tp = tp * dp
        local_experts = experts
        inter_per_expert = intermediate_size // moe_tp

    # w13: [local_experts, 2*inter_per_expert, hidden_dim]  (gate+up fused)
    # w2:  [local_experts, hidden_dim, inter_per_expert]
    shapes = [num_tokens, hidden_dim, local_experts, inter_per_expert, top_k]
    names = ['num_tokens', 'hidden_dim', 'local_experts', 'inter_per_expert', 'top_k']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)
