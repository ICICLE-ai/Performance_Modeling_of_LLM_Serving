"""Build a CALIBRATION-ONLY clustering from replay data.

Decouples the clustering used for the per-cluster calibration factors
from the clustering used for per-cluster regressor selection (the
tuning run's cluster_model.joblib, fixed at its own n_clusters): this
script fits a fresh KMeans with ANY --n-clusters on the replayed busy
steps and writes

    <output-dir>/calibration_cluster_model_k<k>.joblib
        {"columns", "mu", "sd", "kmeans"} — same dict format as the
        tuning run's cluster_model.joblib
    <output-dir>/calibration_summary_k<k>.csv
        cluster_number, steps, time_pct_err_mean, time_pct_err_std,
        energy_pct_err_mean, energy_pct_err_std — same columns the
        simulator's calibration loader reads

Input: an additional_regressors step_errors_busy.csv (one row per
replayed busy step: the 4 clustering features + the replay-vs-real
time/energy errors).

Usage:
    python build_calibration_clusters.py \
        --step-errors-csv .../step_errors_busy.csv \
        --n-clusters 10 --output-dir <folder>
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

FEATURE_COLUMNS = ["num_tokens", "num_reqs", "total_kv_blocks",
                   "global_total_tokens"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step-errors-csv", required=True,
                        help="additional_regressors step_errors_busy.csv "
                             "(features + replay-vs-real errors per step)")
    parser.add_argument("--n-clusters", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    frame = pd.read_csv(args.step_errors_csv)
    features = frame[FEATURE_COLUMNS].to_numpy(float)
    mu = features.mean(axis=0)
    sd = features.std(axis=0)
    sd[sd == 0] = 1.0
    kmeans = KMeans(n_clusters=args.n_clusters, random_state=args.seed,
                    n_init=10).fit((features - mu) / sd)
    labels = kmeans.labels_

    rows = []
    for cluster_number in range(args.n_clusters):
        member = labels == cluster_number
        rows.append({
            "cluster_number": cluster_number,
            "steps": int(member.sum()),
            "time_pct_err_mean": frame.loc[member, "time_pct_err"].mean(),
            "time_pct_err_std": frame.loc[member, "time_pct_err"].std(),
            "energy_pct_err_mean":
                frame.loc[member, "energy_pct_err"].mean(),
            "energy_pct_err_std":
                frame.loc[member, "energy_pct_err"].std(),
        })
    summary = pd.DataFrame(rows)

    os.makedirs(args.output_dir, exist_ok=True)
    k = args.n_clusters
    model_path = os.path.join(args.output_dir,
                              f"calibration_cluster_model_k{k}.joblib")
    summary_path = os.path.join(args.output_dir,
                                f"calibration_summary_k{k}.csv")
    joblib.dump({"columns": FEATURE_COLUMNS, "mu": mu, "sd": sd,
                 "kmeans": kmeans}, model_path, compress=3)
    summary.to_csv(summary_path, index=False)
    print(f"wrote {model_path}")
    print(f"wrote {summary_path}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
