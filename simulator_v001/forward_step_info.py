"""ForwardStepInfo — packaged per-rank, per-step forward info (§3.1)."""

from dataclasses import dataclass, field


@dataclass
class ForwardStepInfo:
    # Identity
    rank_id: int
    dp_rank: int
    tp_rank: int
    pp_rank: int
    ep_rank: int
    step: int
    timestamp_ns: int

    # Batch shape (from SchedulerOutput; per DP-group)
    num_reqs: int
    num_scheduled_tokens: dict
    total_num_scheduled_tokens: int
    prefill_req_ids: list
    decode_req_ids: list
    req_ids: list
    finished_req_ids: set = field(default_factory=set)

    # KV state
    num_blocks_used: int = 0
    num_free_blocks: int = 0
    block_ids_in_use: list | None = None

    # MoE (optional)
    local_experts: int | None = None
    top_k: int | None = None
    routed_tokens_per_expert: dict | None = None

    # Synthetic cost (filled by cost-model hook)
    fwd_time_us: float | None = None
    fwd_energy_uj: float | None = None

    # Per-step cross-rank visibility (populated by InProcessExecutor; None
    # for single-rank runs). Includes this rank's own view AND every peer's.
    # Each view is the dict returned by compute_rank_view().
    my_view: dict | None = None
    peer_views: dict[int, dict] | None = None  # rank -> view
