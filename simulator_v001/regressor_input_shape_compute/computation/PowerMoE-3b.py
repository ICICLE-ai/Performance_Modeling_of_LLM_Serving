'''
    operator_name_list = [
                            'prepare_inputs',
                            'logitsProcessor',
                            'token_sampler',
                            'embedding',
                            'resnet_mul',
                            'resnet_add',
                            'layer_norm',
                            'QKVParallelLinear',
                            'rotaryEmbedding',
                            'attention',
                            'rowParallelLinear',
                            'moe_gate',
                            'moe'
                         ]

    distributed_config = [dp, pp, tp, ep]
    model_config = [hidden_dim, heads, kv_heads, experts, intermediate_size, top_k, vocab_size, block_size]
    inputs_shape = [num_tokens, num_reqs, total_kv_blocks]

    vocab_size is padded (nearest multiple of 64) from get_model_config()
    local vocab_size per TP = vocab_size_padded // tp
'''


def _with_step_features(shapes, names, distributed_config, inputs_shape):
    """Every operator's output row includes the 4 STEP-level features:
    num_tokens (LOCAL batch), num_reqs, total_kv_blocks and
    global_total_tokens are ALWAYS the FIRST FOUR columns, followed
    by the operator's own remaining dims. inputs_shape may be 3-dim (legacy: global
    falls back to dp * num_tokens) or 4-dim (…, global_total_tokens)."""
    dp = distributed_config[0]
    g = (inputs_shape[3] if len(inputs_shape) > 3
         else dp * inputs_shape[0])
    step_names = ['num_tokens', 'num_reqs', 'total_kv_blocks',
                  'global_total_tokens']
    step_vals = [inputs_shape[0], inputs_shape[1], inputs_shape[2], g]
    d = dict(zip(names, shapes))
    rest = [n for n in names if n not in step_names]
    return step_vals + [d[n] for n in rest], step_names + rest


def prepare_inputs(distributed_config, model_config, inputs_shape):
    """_prepare_inputs: prepares input_ids, positions, slot_mapping on CPU"""
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    shapes = [num_tokens, num_reqs]
    names = ['num_tokens', 'num_reqs']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def logitsProcessor(distributed_config, model_config, inputs_shape):
    """nn.Module: LogitsProcessor - lm_head matmul (tied to embedding weights)"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, vocab_size = model_config[0], model_config[6]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # matmul: [num_reqs, hidden_dim] @ [hidden_dim, vocab_size/tp] -> [num_reqs, vocab_size/tp]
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

    # each TP rank holds [vocab_size_padded/tp, hidden_dim], lookups then all-reduce
    vocab_per_tp = vocab_size // tp

    shapes = [num_tokens, hidden_dim, vocab_per_tp]
    names = ['num_tokens', 'hidden_dim', 'vocab_per_tp']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def resnet_mul(distributed_config, model_config, inputs_shape):
    """aten::mul - scalar multiply (residual_multiplier, embedding_multiplier, etc.)"""
    hidden_dim = model_config[0]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # element-wise: [num_tokens, hidden_dim] * scalar
    shapes = [num_tokens, hidden_dim]
    names = ['num_tokens', 'hidden_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def resnet_add(distributed_config, model_config, inputs_shape):
    """aten::add - residual addition"""
    hidden_dim = model_config[0]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # element-wise: [num_tokens, hidden_dim] + [num_tokens, hidden_dim]
    shapes = [num_tokens, hidden_dim]
    names = ['num_tokens', 'hidden_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def layer_norm(distributed_config, model_config, inputs_shape):
    """nn.Module: RMSNorm - root mean square normalization"""
    hidden_dim = model_config[0]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # RMSNorm on [num_tokens, hidden_dim]
    shapes = [num_tokens, hidden_dim]
    names = ['num_tokens', 'hidden_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def QKVParallelLinear(distributed_config, model_config, inputs_shape):
    """nn.Module: QKVParallelLinear - merged Q, K, V projection"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, heads, kv_heads = model_config[0], model_config[1], model_config[2]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    head_dim = hidden_dim // heads
    # per-TP-rank output: (heads/tp + 2 * kv_heads/tp) * head_dim
    q_out = (heads // tp) * head_dim
    kv_out = 2 * (kv_heads // tp) * head_dim
    qkv_output_dim = q_out + kv_out

    # matmul: [num_tokens, hidden_dim] @ [hidden_dim, qkv_output_dim]
    shapes = [num_tokens, hidden_dim, qkv_output_dim]
    names = ['num_tokens', 'hidden_dim', 'qkv_output_dim_per_tp']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def rotaryEmbedding(distributed_config, model_config, inputs_shape):
    """nn.Module: RotaryEmbedding - Rotary Position Embedding (RoPE)"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, heads, kv_heads = model_config[0], model_config[1], model_config[2]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    head_dim = hidden_dim // heads
    num_q_heads_per_tp = heads // tp
    num_kv_heads_per_tp = kv_heads // tp

    # applies rotation to Q [num_tokens, q_heads/tp, head_dim]
    # and K [num_tokens, kv_heads/tp, head_dim]
    shapes = [num_tokens, num_q_heads_per_tp, num_kv_heads_per_tp, head_dim]
    names = ['num_tokens', 'num_q_heads_per_tp', 'num_kv_heads_per_tp', 'head_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def attention(distributed_config, model_config, inputs_shape):
    """nn.Module: Attention - Flash Attention with KV cache"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, heads, kv_heads, block_size = model_config[0], model_config[1], model_config[2], model_config[7]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    head_dim = hidden_dim // heads
    num_q_heads_per_tp = heads // tp
    num_kv_heads_per_tp = kv_heads // tp

    # Q: [num_tokens, q_heads/tp, head_dim]
    # KV cache: [total_kv_blocks, block_size, kv_heads/tp, head_dim]
    shapes = [num_tokens, num_reqs, num_q_heads_per_tp, num_kv_heads_per_tp, head_dim, total_kv_blocks, block_size]
    names = ['num_tokens', 'num_reqs', 'num_q_heads_per_tp', 'num_kv_heads_per_tp', 'head_dim', 'total_kv_blocks', 'block_size']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def rowParallelLinear(distributed_config, model_config, inputs_shape):
    """nn.Module: RowParallelLinear - attention output projection (o_proj)"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, heads = model_config[0], model_config[1]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    head_dim = hidden_dim // heads
    # input per TP rank: [num_tokens, (heads/tp) * head_dim] = [num_tokens, hidden_dim/tp]
    input_dim_per_tp = (heads // tp) * head_dim

    # matmul: [num_tokens, hidden_dim/tp] @ [hidden_dim/tp, hidden_dim]
    shapes = [num_tokens, input_dim_per_tp, hidden_dim]
    names = ['num_tokens', 'input_dim_per_tp', 'hidden_dim']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def moe_gate(distributed_config, model_config, inputs_shape):
    """nn.Module: ReplicatedLinear - MoE router/gate (not TP-sharded)"""
    hidden_dim, experts = model_config[0], model_config[3]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    # matmul: [num_tokens, hidden_dim] @ [hidden_dim, num_experts] -> [num_tokens, num_experts]
    shapes = [num_tokens, hidden_dim, experts]
    names = ['num_tokens', 'hidden_dim', 'num_experts']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)


def moe(distributed_config, model_config, inputs_shape):
    """nn.Module: FusedMoE - top-k expert computation with SwiGLU"""
    dp, pp, tp, ep = distributed_config
    hidden_dim, experts, intermediate_size, top_k = model_config[0], model_config[3], model_config[4], model_config[5]
    num_tokens, num_reqs, total_kv_blocks = inputs_shape[:3]

    if ep:
        # EP on: experts distributed across ranks, full intermediate per expert
        ep_size = tp * dp
        local_experts = experts // ep_size
        inter_per_expert = intermediate_size
    else:
        # EP off: all experts on every rank, intermediate TP-sharded
        moe_tp = tp * dp
        local_experts = experts
        inter_per_expert = intermediate_size // moe_tp

    # w13: [local_experts, 2*inter_per_expert, hidden_dim]  (gate+up fused)
    # w2:  [local_experts, hidden_dim, inter_per_expert]     (down)
    # num_tokens = the LOCAL batch (uniform meaning across all operators).
    # The moe kernel runs AFTER the EP dispatch gather and processes the
    # GATHERED row count — that count is the global_total_tokens STEP
    # feature the decoder appends to every operator row; the moe
    # regressor learns its cost from that column.
    shapes = [num_tokens, hidden_dim, local_experts, inter_per_expert, top_k]
    names = ['num_tokens', 'hidden_dim', 'local_experts', 'inter_per_expert', 'top_k']
    return _with_step_features(shapes, names, distributed_config, inputs_shape)
