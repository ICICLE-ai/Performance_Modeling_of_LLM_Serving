"""
Train the tree-based additional regressors (random forest + xgboost,
both saved) for inter_step_power, dummy_step_power and step_errors_busy
(two outputs). The tree-model tuning code (originally
regressor/tree_models_tunning.py) is MERGED into this file — the
folder keeps only three python scripts and imports nothing from other
folders.

Flow per requested name:
    data_extractors.<name>(...)  ->  <output_folder>/<name>.csv
    operator_tunning(<output_folder>, <name>, x_columns, y_columns)
    (step_errors_busy: tune_with_mae — see MAE_METRIC_NAMES)

Output structure (after a full run):
    <output_folder>/
    ├── inter_step_power.csv          # extracted training set per name:
    ├── dummy_step_power.csv          #   x_columns + y_columns (+ dp_rank,
    ├── step_errors_busy.csv          #   global_rank for the first two)
    └── regressors/
        ├── tunning_summary.csv       # 2 rows per name: (name, model,
        │                             #   best_params json, per-target
        │                             #   best_error json). Metric:
        │                             #   |pred-y|/y (MAPE fraction) for
        │                             #   the positive-target names;
        │                             #   mean(|pred-y|) (MAE, pct
        │                             #   points) for step_errors_busy
        │                             #   (signed targets)
        ├── inter_step_power_random_forest.joblib
        ├── inter_step_power_xgboost.joblib
        ├── dummy_step_power_random_forest.joblib
        ├── dummy_step_power_xgboost.joblib
        ├── step_errors_busy_random_forest.joblib
        └── step_errors_busy_xgboost.joblib
<output_folder>/regressors is the folder to pass as --regressor-folder
(CLI) / regressor_folder (predict_additional) at inference time; its
summary is what picks the better model per target.

Usage:
    python train_regressors.py --profile-dir <decode run dir> \
        [--replay-dir <replay dir with {part}_{parts}/>] \
        --output-folder <folder> [--names ...] [--override]

step_errors_busy needs --replay-dir and is skipped (with a message)
without it. Training uses GridSearchCV with 5-fold CV — run it as a
CPU job, not on a login node.
"""

import argparse
import csv
import glob
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.multioutput import MultiOutputRegressor

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

import data_extractors

# ═══════ tree-model tuning (merged from regressor/tree_models_tunning.py) ═══

REGRESSOR_SUBDIR = "regressors"
SUMMARY_FILENAME = "tunning_summary.csv"
SUMMARY_HEADER = ["operator", "model", "best_params", "best_error"]


def xgboost_tuning(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    param_grid = {
        'estimator__n_estimators': [200, 400, 800],
        'estimator__max_depth': [4, 6, 8],
        'estimator__learning_rate': [0.03, 0.1],
        'estimator__subsample': [0.8, 1.0],
        'estimator__colsample_bytree': [0.8, 1.0],
        'estimator__reg_alpha': [0, 0.1],
        'estimator__reg_lambda': [1.0, 2.0],
        'estimator__min_child_weight': [1, 5],
    }

    xgb_reg = MultiOutputRegressor(
        xgb.XGBRegressor(objective='reg:squarederror', random_state=42),
        n_jobs=-1,
    )

    grid_search = GridSearchCV(estimator=xgb_reg, param_grid=param_grid,
                               cv=5, scoring='neg_mean_squared_error',
                               verbose=0, n_jobs=-1)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    predictions = best_model.predict(X_test)
    error = np.abs(predictions - y_test) / y_test
    return error.mean(axis=0), grid_search.best_params_, best_model


def random_forest_tuning(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)

    param_grid = {
        'estimator__n_estimators': [200, 500],
        'estimator__max_depth': [None, 10, 20],
        'estimator__min_samples_split': [2, 5],
        'estimator__min_samples_leaf': [1, 2, 4],
        'estimator__max_features': ['sqrt', None],
    }

    rf = MultiOutputRegressor(
        RandomForestRegressor(random_state=42),
        n_jobs=-1,
    )

    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5,
                               scoring='neg_mean_squared_error',
                               n_jobs=-1, verbose=0)
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    predictions = best_model.predict(X_test)
    error = np.abs(predictions - y_test) / y_test
    return error.mean(axis=0), grid_search.best_params_, best_model


def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path, compress=3)


def _summary_has_operator(summary_path, operator_name):
    """Return True if `tunning_summary.csv` already has any row for
    `operator_name`. False if the file doesn't exist or has no such row.
    """
    if not os.path.exists(summary_path):
        return False
    try:
        df = pd.read_csv(summary_path)
    except pd.errors.EmptyDataError:
        return False
    return ('operator' in df.columns
            and (df['operator'] == operator_name).any())


def _drop_operator_from_summary(summary_path, operator_name):
    """Remove all rows for `operator_name` from `tunning_summary.csv`,
    preserving header + rows for other operators. No-op if file missing.
    """
    if not os.path.exists(summary_path):
        return
    df = pd.read_csv(summary_path)
    kept = df[df['operator'] != operator_name]
    kept.to_csv(summary_path, index=False)


def operator_tunning(data_folders, operator_name, input_cols, target_cols):
    """Tune RF + XGBoost for one operator and persist BOTH models.

    data_folders: ONE folder path or a list of folder paths. Every
    existing <operator_name>.csv among them is read and the frames are
    CONCATENATED before fitting. Models + tunning_summary.csv go to the
    FIRST folder's regressors/ subdir.

    Both fitted models are saved so the caller can pick which one to
    use at prediction time. Per-output errors for every target are
    recorded in tunning_summary.csv — one row per (operator, model).
    """
    if isinstance(data_folders, str):
        data_folders = [data_folders]
    data_folder = data_folders[0]
    csv_paths = [os.path.join(d, operator_name + '.csv')
                 for d in data_folders]
    csv_paths = [p for p in csv_paths if os.path.exists(p)]
    df = pd.concat([pd.read_csv(p) for p in csv_paths], ignore_index=True)
    X = df[input_cols].values
    y = df[target_cols].values

    print(f'Tuning {operator_name} (n_rows={len(df)} from '
          f'{len(csv_paths)} csv(s), '
          f'n_inputs={len(input_cols)}, n_targets={len(target_cols)})')

    results = [
        ('random_forest', random_forest_tuning(X, y)),
        ('xgboost',       xgboost_tuning(X, y)),
    ]

    regressor_folder = os.path.join(data_folder, REGRESSOR_SUBDIR)
    summary_path = os.path.join(regressor_folder, SUMMARY_FILENAME)
    write_header = not os.path.exists(summary_path)

    for model_name, (err, params, model) in results:
        save_model(model, os.path.join(
            regressor_folder, f'{operator_name}_{model_name}.joblib'))
        per_target_err = dict(zip(target_cols, err.tolist()))
        with open(summary_path, 'a', newline='') as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(SUMMARY_HEADER)
                write_header = False
            w.writerow([operator_name, model_name, json.dumps(params),
                        json.dumps(per_target_err)])
        print(f'  {model_name}: {per_target_err}')

# ═══════════════════ end of merged tuning code ═════════════════════════════


REGRESSOR_SPECS = {
    "inter_step_power": {
        "x_columns": ["previous_step_power(w)", "inter_step_gap(us)"],
        "y_columns": ["inter_step_gap_power(w)"],
    },
    "dummy_step_power": {
        "x_columns": ["inter_step_gap_power(w)", "step_time(us)"],
        "y_columns": ["step_power(w)"],
    },
    "step_errors_busy": {
        "x_columns": ["num_tokens", "num_reqs", "total_kv_blocks",
                      "global_total_tokens", "inter_step_gap_power(w)"],
        "y_columns": ["time_pct_err", "energy_pct_err"],
    },
}

# Names whose targets are SIGNED (pct errors around 0): the reference
# metric |pred - y| / y is invalid for them — negative truths flip
# terms' signs (means can cancel below 0) and near-zero truths inflate
# them. Their summary rows record MAE = mean(|pred - y|) instead, in
# the target's own units (percentage points); min-based model
# selection at inference stays correct.
MAE_METRIC_NAMES = {"step_errors_busy"}


def tune_with_mae(data_folder, name, input_cols, target_cols):
    """Same flow, grids and artifacts as operator_tunning, but the
    summary's best_error records per-target MAE on the held-out split.
    The models themselves are identical (GridSearchCV scores by MSE
    either way); only the REPORTED metric differs.
    train_test_split(random_state=42) reproduces the exact test split
    the tuning functions used internally."""
    frame = pd.read_csv(os.path.join(data_folder, name + ".csv"))
    X = frame[input_cols].values
    y = frame[target_cols].values
    print(f"Tuning {name} (n_rows={len(frame)}, "
          f"n_inputs={len(input_cols)}, n_targets={len(target_cols)}, "
          f"metric=MAE)")

    results = [
        ("random_forest", random_forest_tuning(X, y)),
        ("xgboost", xgboost_tuning(X, y)),
    ]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2,
                                            random_state=42)

    regressor_folder = os.path.join(data_folder, REGRESSOR_SUBDIR)
    summary_path = os.path.join(regressor_folder, SUMMARY_FILENAME)
    write_header = not os.path.exists(summary_path)
    for model_name, (_, params, model) in results:
        save_model(model, os.path.join(regressor_folder,
                                       f"{name}_{model_name}.joblib"))
        mae = np.abs(model.predict(X_test) - y_test).mean(axis=0)
        per_target_mae = dict(zip(target_cols,
                                  np.asarray(mae).ravel().tolist()))
        with open(summary_path, "a", newline="") as handle:
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(SUMMARY_HEADER)
                write_header = False
            writer.writerow([name, model_name, json.dumps(params),
                             json.dumps(per_target_mae)])
        print(f"  {model_name}: {per_target_mae}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-dir", required=True,
                        help="decode run dir with "
                             "<dp_rank>/<global_rank>_part<n>.csv inside")
    parser.add_argument("--replay-dir", default=None,
                        help="replay dir with {part}_{parts}/ subfolders "
                             "(required for step_errors_busy)")
    parser.add_argument("--cluster-dir", default=None,
                        help="a tuning run's cluster folder (holds "
                             "step_lists/<c>_steps.csv); required for "
                             "--step-errors-mode per_cluster")
    parser.add_argument("--step-errors-mode", default="all",
                        choices=["all", "per_cluster"],
                        help="step_errors_busy scope: 'all' = ONE "
                             "regressor over all busy steps; "
                             "'per_cluster' = one regressor per "
                             "cluster (step_errors_busy_cluster_<c>, "
                             "needs --cluster-dir), no all-steps model")
    parser.add_argument("--output-folder", required=True,
                        help="where <name>.csv and regressors/ are written")
    parser.add_argument("--names", nargs="+",
                        default=list(REGRESSOR_SPECS),
                        choices=list(REGRESSOR_SPECS),
                        help="which regressors to train (default: all)")
    parser.add_argument("--override", action="store_true",
                        help="retune names already in tunning_summary.csv "
                             "(default: skip them)")
    args = parser.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    summary_path = os.path.join(args.output_folder, REGRESSOR_SUBDIR,
                                SUMMARY_FILENAME)

    for name in args.names:
        if name == "step_errors_busy" and not args.replay_dir:
            print(f"Skip {name}: needs --replay-dir.")
            continue
        per_cluster = (name == "step_errors_busy"
                       and args.step_errors_mode == "per_cluster")
        if per_cluster and not args.cluster_dir:
            print(f"Skip {name}: --step-errors-mode per_cluster needs "
                  f"--cluster-dir.", file=sys.stderr)
            continue
        if not per_cluster and _summary_has_operator(summary_path, name):
            if not args.override:
                print(f"Skip {name}: already in {SUMMARY_FILENAME} "
                      f"(pass --override to retune).")
                continue
            print(f"Override {name}: dropping old rows from "
                  f"{SUMMARY_FILENAME}.")
            _drop_operator_from_summary(summary_path, name)

        if name == "step_errors_busy":
            frame = data_extractors.step_errors_busy(args.profile_dir,
                                                     args.replay_dir)
        else:
            frame = getattr(data_extractors, name)(args.profile_dir)
        csv_path = os.path.join(args.output_folder, f"{name}.csv")
        frame.to_csv(csv_path, index=False)
        print(f"{name}: {len(frame)} rows -> {csv_path}")

        spec = REGRESSOR_SPECS[name]
        if not per_cluster:
            try:
                if name in MAE_METRIC_NAMES:
                    tune_with_mae(args.output_folder, name,
                                  spec["x_columns"], spec["y_columns"])
                else:
                    operator_tunning([args.output_folder], name,
                                     spec["x_columns"], spec["y_columns"])
            except Exception as error:
                print(f"ERROR tuning {name}: {type(error).__name__}: "
                      f"{error}. Continuing to next name.",
                      file=sys.stderr)
            continue

        # per-cluster step_errors_busy models: split the extracted rows
        # by the tuning run's cluster step lists and tune each subset
        # the same way (same inputs/targets, MAE summary metric)
        list_paths = sorted(glob.glob(os.path.join(
            args.cluster_dir, "step_lists", "[0-9]*_steps.csv")))
        if not list_paths:
            print(f"ERROR: no step_lists/<c>_steps.csv under "
                  f"{args.cluster_dir}", file=sys.stderr)
        for list_path in list_paths:
            cluster_number = int(
                os.path.basename(list_path).split("_")[0])
            cluster_name = f"step_errors_busy_cluster_{cluster_number}"
            if _summary_has_operator(summary_path, cluster_name):
                if not args.override:
                    print(f"Skip {cluster_name}: already in "
                          f"{SUMMARY_FILENAME} (pass --override "
                          f"to retune).")
                    continue
                print(f"Override {cluster_name}: dropping old rows "
                      f"from {SUMMARY_FILENAME}.")
                _drop_operator_from_summary(summary_path, cluster_name)
            wanted_steps = set(
                pd.read_csv(list_path)["step"].astype(int))
            subset = frame[frame["step"].isin(wanted_steps)]
            subset_csv = os.path.join(args.output_folder,
                                      f"{cluster_name}.csv")
            subset.to_csv(subset_csv, index=False)
            print(f"{cluster_name}: {len(subset)} of {len(frame)} "
                  f"rows -> {subset_csv}")
            if len(subset) == 0:
                print(f"Skip {cluster_name}: none of its steps have a "
                      f"replay row (failed_steps.csv, or not replayed) "
                      f"— no error targets to train on.")
                continue
            try:
                tune_with_mae(args.output_folder, cluster_name,
                              spec["x_columns"], spec["y_columns"])
            except Exception as error:
                print(f"ERROR tuning {cluster_name}: "
                      f"{type(error).__name__}: {error}. "
                      f"Continuing.", file=sys.stderr)


if __name__ == "__main__":
    main()
