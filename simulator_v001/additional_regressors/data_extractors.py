"""
Data extractors for the additional regressors: inter-step gap power,
dummy-step power, and step-level replay error.

Common conventions (all three functions):
  - profile folder = a decode run dir with <dp_rank>/<global_rank>_part<n>.csv
    inside; read every rank's parts, concatenate them in step order, and
    process each (dp_rank, global_rank) chain independently (a "previous
    row" never crosses ranks or runs).
  - power columns are in W (uj / us gives W directly).
  - a row is DROPPED when any needed field is empty or non-positive
    (first row of a chain has no previous row and usually no gap; gap
    columns are empty when step_start <= previous step_end) — outputs
    carry no NaN rows.
  - step-id gaps (async-scheduler ids without an execution) need no
    handling: inter_step_gap(us) is already previous-RECORDED-row based.
  - each function RETURNS one pandas DataFrame; the caller saves it.

def inter_step_power(profile_dir)
  One output row per profile row that has a previous row and a usable gap:
    1. previous_step_power(w)   = previous row step_energy(uj)/step_time(us)
    2. inter_step_gap(us)       = current row inter_step_gap(us)
    3. inter_step_gap_power(w)  = inter_step_gap_energy(uj)/inter_step_gap(us)
    + dp_rank, global_rank      (group keys, kept for filtering)
  Regressor: predict 3 from (1, 2) — the gap-power decay model: holds
  near previous_step_power for short gaps (power-sample hold), decays
  to the idle floor for long ones.

def dummy_step_power(profile_dir)
  Same reading rules, but ONLY rows with num_reqs == 0: the 1-token
  dummy forwards of idle DP ways (DP>1 profiles), plus the dummy steps
  the async scheduler generates when no new requests come.
    1. inter_step_gap_power(w)  = the gap BEFORE the dummy step
                                  (ambient idle-power state)
    2. step_time(us)
    3. step_power(w)            = step_energy(uj)/step_time(us)
    + dp_rank, global_rank
  Regressor: predict 3 from (1, 2) — dummy-step power from the ambient
  power it starts at and its duration.

def step_errors_busy(profile_dir, replay_dir)
  Join the replay's dp0 ACC step table with the profile's dp0 rows ON
  step id (valid here: replay rows are keyed by the REFERENCE way's own
  step ids — cross-way matching was already done inside the replay).
  Replay side: concatenate steps_synced_acc_dp0_pp0.csv from every
  {part}_{parts}/ subfolder of replay_dir AND from the replay root
  (fill-in reruns of previously failed steps write there; the parts'
  failed_steps.csv can be stale). Drop duplicate step ids, keep first. One output row per replay row whose profile row has a
  usable gap:
    0. step                    (kept for per-cluster splitting; not a
                                model input)
    1. num_tokens, num_reqs, total_kv_blocks, global_total_tokens
       (from the replay row)
    2. inter_step_gap_power(w)  = inter_step_gap_energy(uj)/inter_step_gap(us)
                                  of the profile row LOOKED UP BY the
                                  replay row's step id — ambient power
                                  right before the step
    3. time_pct_err
    4. energy_pct_err
  Drop-rule exception: the pct errors are SIGNED (positive and
  negative both valid) — they must only be present; only
  inter_step_gap_power(w) must be positive.
  Regressor: predict (3, 4) from (1, 2) — the step-level error model
  over the step's shape features and its pre-step power state.
"""

import glob
import os

import numpy as np
import pandas as pd


PROFILE_COLUMNS = ["step", "num_reqs", "step_time(us)", "step_energy(uj)",
                   "inter_step_gap(us)", "inter_step_gap_energy(uj)"]


def _read_profile_rows(profile_dir: str) -> pd.DataFrame:
    """All ranks' decode rows of a profile run dir, parts concatenated,
    sorted by step within each (dp_rank, global_rank) chain. Numeric
    columns coerced (empty cells -> NaN)."""
    paths = sorted(glob.glob(os.path.join(profile_dir, "*", "*_part*.csv")))
    if not paths:
        raise FileNotFoundError(
            f"no <dp_rank>/<global_rank>_part<n>.csv under {profile_dir}")
    frames = []
    for path in paths:
        frame = pd.read_csv(path, usecols=PROFILE_COLUMNS)
        base = os.path.basename(path)
        frame["dp_rank"] = int(os.path.basename(os.path.dirname(path)))
        frame["global_rank"] = int(base.split("_part")[0])
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    for column in PROFILE_COLUMNS:
        rows[column] = pd.to_numeric(rows[column], errors="coerce")
    return rows.sort_values(["dp_rank", "global_rank", "step"]) \
               .reset_index(drop=True)


def _drop_unusable(frame: pd.DataFrame, value_columns: list) -> pd.DataFrame:
    """The common drop rule: keep only rows where every value column is
    finite and > 0."""
    mask = pd.Series(True, index=frame.index)
    for column in value_columns:
        values = frame[column]
        mask &= values.notna() & np.isfinite(values) & (values > 0)
    return frame[mask].reset_index(drop=True)


def inter_step_power(profile_dir: str) -> pd.DataFrame:
    rows = _read_profile_rows(profile_dir)
    out_frames = []
    for (dp_rank, global_rank), chain in rows.groupby(
            ["dp_rank", "global_rank"], sort=True):
        previous_time = chain["step_time(us)"].shift(1)
        previous_energy = chain["step_energy(uj)"].shift(1)
        out_frames.append(pd.DataFrame({
            "previous_step_power(w)": previous_energy / previous_time,
            "inter_step_gap(us)": chain["inter_step_gap(us)"],
            "inter_step_gap_power(w)":
                chain["inter_step_gap_energy(uj)"]
                / chain["inter_step_gap(us)"],
            "dp_rank": dp_rank,
            "global_rank": global_rank,
        }))
    out = pd.concat(out_frames, ignore_index=True)
    return _drop_unusable(out, ["previous_step_power(w)",
                                "inter_step_gap(us)",
                                "inter_step_gap_power(w)"])


def dummy_step_power(profile_dir: str) -> pd.DataFrame:
    rows = _read_profile_rows(profile_dir)
    rows = rows[rows["num_reqs"] == 0]
    out = pd.DataFrame({
        "inter_step_gap_power(w)":
            rows["inter_step_gap_energy(uj)"] / rows["inter_step_gap(us)"],
        "step_time(us)": rows["step_time(us)"],
        "step_power(w)": rows["step_energy(uj)"] / rows["step_time(us)"],
        "dp_rank": rows["dp_rank"],
        "global_rank": rows["global_rank"],
    }).reset_index(drop=True)
    return _drop_unusable(out, ["inter_step_gap_power(w)",
                                "step_time(us)", "step_power(w)"])


def step_errors_busy(profile_dir: str, replay_dir: str) -> pd.DataFrame:
    # replay side: dp0 acc tables from every {part}_{parts}/ subfolder
    # AND from the replay root — fill-in reruns (steps recovered after
    # a fix; failed_steps.csv may be stale) write their rows there
    replay_paths = sorted(
        glob.glob(os.path.join(replay_dir, "*_*",
                               "steps_synced_acc_dp0_pp0.csv"))
        + glob.glob(os.path.join(replay_dir,
                                 "steps_synced_acc_dp0_pp0.csv")))
    if not replay_paths:
        raise FileNotFoundError(
            f"no steps_synced_acc_dp0_pp0.csv under {replay_dir} "
            f"(root or */)")
    replay = pd.concat([pd.read_csv(p) for p in replay_paths],
                       ignore_index=True) \
        .drop_duplicates("step", keep="first")

    # profile side: dp0's first rank carries the reference step rows
    rows = _read_profile_rows(profile_dir)
    rows = rows[rows["dp_rank"] == 0]
    rows = rows[rows["global_rank"] == rows["global_rank"].min()]
    gap_power = pd.DataFrame({
        "step": rows["step"].astype(int),
        "inter_step_gap_power(w)":
            rows["inter_step_gap_energy(uj)"] / rows["inter_step_gap(us)"],
    })

    out = replay.merge(gap_power, on="step", how="inner")
    # step is kept so the caller can split the rows by the tuning run's
    # cluster step lists (per-cluster models); it is NOT a model input
    out = out[["step", "num_tokens", "num_reqs", "total_kv_blocks",
               "global_total_tokens", "inter_step_gap_power(w)",
               "time_pct_err", "energy_pct_err"]]
    # pct errors are signed — only require them present, not positive
    out = out.dropna(subset=["time_pct_err", "energy_pct_err"])
    return _drop_unusable(out, ["inter_step_gap_power(w)"]) \
        .reset_index(drop=True)
