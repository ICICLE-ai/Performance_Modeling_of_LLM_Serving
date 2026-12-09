'''
    Shape-compute module for mistralai/Mixtral-8x7B-Instruct-v0.1.

    operator_name_list (matches YAML):
        [
            'prepare_inputs',
            'logitsProcessor',
            'token_sampler',
            'embedding',
            'layer_norm',          # input + post_attn RMSNorm (same shape)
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

    Architectural notes (from config.json / vllm/model_executor/models/mixtral.py):
      - 32 transformer layers, hidden_size=4096, intermediate_size=14336
      - 32 query heads, 8 KV heads (GQA 4:1), head_dim=128 = hidden_size/num_heads
        (so model_config[8] == 4096//32; no special handling needed)
      - 8 experts/layer, top-k=2 (single MoE FFN per layer, no shared expert)
      - 2 RMSNorms per layer (input_layernorm + post_attention_layernorm),
        both on [T, hidden_dim]. No q_norm / k_norm (Qwen3-only).
      - Standard residual connections, fused into fused_add_rms_norm — no
        standalone aten::add for the residual.
      - No μP scaling, so no aten::mul / resnet_mul.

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
    """Prefer the explicit head_dim from model_config[8]; fall back to
    hidden_dim // heads. For Mixtral both are 128 (4096/32)."""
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
    """nn.Module: LogitsProcessor - lm_head matmul (NOT tied to embedding)"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, vocab_size = model_config[0], model_config[6]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # matmul: [num_reqs, hidden_dim] @ [hidden_dim, vocab_size/tp]
    # then all-gather across TP ranks
    vocab_per_tp = vocab_size // tp

    shapes = [num_reqs, hidden_dim, vocab_per_tp]
    names = ['num_reqs', 'hidden_dim', 'vocab_per_tp']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def token_sampler(distributed_config, model_config, inputs_shape):
    """nn.Module: Sampler / TopKTopPSampler - samples next tokens from logits"""
    vocab_size = model_config[6]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # input: logits [num_reqs, vocab_size]
    shapes = [num_reqs, vocab_size]
    names = ['num_reqs', 'vocab_size']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def embedding(distributed_config, model_config, inputs_shape):
    """nn.Module: VocabParallelEmbedding - token embedding lookup"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, vocab_size = model_config[0], model_config[6]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # each TP rank holds [vocab_size_padded/tp, hidden_dim]
    vocab_per_tp = vocab_size // tp

    shapes = [num_tokens, hidden_dim, vocab_per_tp]
    names = ['num_tokens', 'hidden_dim', 'vocab_per_tp']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def layer_norm(distributed_config, model_config, inputs_shape):
    """nn.Module: RMSNorm - input_layernorm + post_attention_layernorm.
    Both have input shape [num_tokens, hidden_dim] in Mixtral.
    """
    hidden_dim = model_config[0]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    shapes = [num_tokens, hidden_dim]
    names = ['num_tokens', 'hidden_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def QKVParallelLinear(distributed_config, model_config, inputs_shape):
    """nn.Module: QKVParallelLinear - merged Q, K, V projection.

    For Mixtral: hidden=4096, heads=32, kv_heads=8, head_dim=128.
    Per-rank output at TP=4: (32/4 + 2*8/4)*128 = (8 + 4)*128 = 1536.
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

    # Q: [num_tokens, q_heads/tp, head_dim]
    # KV cache: [total_kv_blocks, block_size, kv_heads/tp, head_dim]
    shapes = [num_tokens, num_reqs, num_q_heads_per_tp, num_kv_heads_per_tp,
              head_dim, total_kv_blocks, block_size]
    names = ['num_tokens', 'num_reqs', 'num_q_heads_per_tp',
             'num_kv_heads_per_tp', 'head_dim', 'total_kv_blocks', 'block_size']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def rowParallelLinear(distributed_config, model_config, inputs_shape):
    """nn.Module: RowParallelLinear - attention output projection (o_proj).

    For Mixtral at TP=4: input dim per rank = (32/4)*128 = 1024,
    output = hidden_dim = 4096 (full, will be all-reduced).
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
    """nn.Module: ReplicatedLinear - MoE router/gate (8-way, not TP-sharded)"""
    hidden_dim, experts = model_config[0], model_config[3]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # matmul: [num_tokens, hidden_dim] @ [hidden_dim, 8] -> [num_tokens, 8]
    shapes = [num_tokens, hidden_dim, experts]
    names = ['num_tokens', 'hidden_dim', 'num_experts']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def moe(distributed_config, model_config, inputs_shape):
    """nn.Module: FusedMoE - top-2 expert computation with SwiGLU.

    Mixtral specifics: experts=8, top_k=2, intermediate_size=14336.
    When ep=False (default): each rank holds all 8 experts, intermediate
    is TP-sharded → inter_per_expert = 14336/tp.
    When ep=True: 8 experts split across (tp*dp) ranks, full intermediate.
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
