"""
Predict with the trained additional regressors. The best-model-per-
target prediction logic (originally regressor/tree_models_tunning.py)
is MERGED into this file — the folder keeps only three python scripts
and imports nothing from other folders.

Python use:
    from infer_regressors import predict_additional
    rows = predict_additional("step_errors_busy", X, regressor_folder)
    # X: 2D array in the spec's x_columns order
    # -> [n_samples, n_targets] lists, targets in y_columns order

CLI use (input CSV must carry the spec's x_columns, e.g. an extractor
output csv):
    python infer_regressors.py --regressor-folder <.../regressors> \
        --name inter_step_power --input-csv <rows.csv> \
        [--output-csv <path>]
Writes the input rows plus one predicted_<target> column per target
(default output: <input>_predicted.csv next to the input).
"""

import argparse
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, THIS_DIR)

from train_regressors import REGRESSOR_SPECS, SUMMARY_FILENAME

# ═══ best-model-per-target predict (merged from
#     regressor/tree_models_tunning.py) ═══


def load_model(path):
    return joblib.load(path)


def predict(X, regressor_folder, operator_name, targets):
    """Predict one or more targets for `operator_name` using the best
    saved models.

    Args:
        X: 2D array of input features.
        regressor_folder: folder containing tunning_summary.csv and
            <operator>_<model>.joblib artifacts.
        operator_name: matches the 'operator' column in
            tunning_summary.csv.
        targets: list[str] of y-column names used at tuning time. Each
            target may pick a different underlying model (the one with
            the smallest error for that target). Models shared across
            targets are only loaded + called once.

    Returns:
        list[list[float]] with shape [n_samples, len(targets)] — one
        inner list per input sample, each holding predictions in the
        same order as `targets`.

    Raises:
        TypeError: targets is not a list of strings.
        FileNotFoundError: tunning_summary.csv or a needed model
            .joblib is missing.
        KeyError: operator_name not present in the summary.
        ValueError: any target not present in the saved rows'
            best_error dicts.
    """
    if (not isinstance(targets, list)
            or not all(isinstance(t, str) for t in targets)):
        raise TypeError(
            f'targets must be a list of strings, got '
            f'{type(targets).__name__} ({targets!r}). Wrap single '
            f"targets in a list, e.g. ['time_pct_err'].")

    summary_path = os.path.join(regressor_folder, SUMMARY_FILENAME)
    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            f'Summary file not found: {summary_path}. '
            f'Run train_regressors.py first.')

    df = pd.read_csv(summary_path)
    op_rows = df[df['operator'] == operator_name]
    if op_rows.empty:
        known = sorted(df['operator'].unique().tolist())
        raise KeyError(
            f"Operator '{operator_name}' not in {summary_path}. "
            f"Known: {known}")

    known_targets = list(json.loads(op_rows.iloc[0]['best_error']).keys())
    missing = [t for t in targets if t not in known_targets]
    if missing:
        raise ValueError(
            f"Target(s) {missing} not in best_error for operator "
            f"'{operator_name}'. Known targets: {known_targets}")

    # Pick the best (model_name, row) per target.
    per_target_best = {}
    for t in targets:
        errs = op_rows['best_error'].apply(lambda s: json.loads(s)[t])
        per_target_best[t] = op_rows.loc[errs.idxmin(), 'model']

    # Load each unique model once, predict, slice out needed columns.
    preds_by_target = {}
    for model_name in set(per_target_best.values()):
        model_path = os.path.join(regressor_folder,
                                  f'{operator_name}_{model_name}.joblib')
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f'Model file missing: {model_path}. '
                f'Summary points to this file but it is not on disk.')
        preds = load_model(model_path).predict(X)
        for t, m in per_target_best.items():
            if m == model_name:
                idx = known_targets.index(t)
                preds_by_target[t] = (preds[:, idx] if preds.ndim == 2
                                      else preds)

    if not targets:
        return []
    stacked = np.stack([preds_by_target[t] for t in targets], axis=1)
    return stacked.tolist()

# ═══════════════════ end of merged predict code ════════════════════════════


def predict_additional(name: str, X, regressor_folder: str,
                       targets: list | None = None) -> list:
    """Predict one additional regressor's target(s) for a batch of rows.

    Args:
        name: which regressor — one of
            'inter_step_power'  (X: previous_step_power(w),
                                    inter_step_gap(us))
            'dummy_step_power'  (X: inter_step_gap_power(w),
                                    step_time(us))
            'step_errors_busy'  (X: num_tokens, num_reqs,
                                    total_kv_blocks,
                                    global_total_tokens,
                                    inter_step_gap_power(w))
        X: 2D array-like [n_samples, n_features] — one row per sample,
            columns EXACTLY in that name's x_columns order above
            (REGRESSOR_SPECS[name]['x_columns']); e.g. a numpy array,
            list of lists, or frame[spec['x_columns']].values.
        regressor_folder: the training run's
            <output_folder>/regressors, as written by
            train_regressors.py:
                <output_folder>/regressors/
                ├── tunning_summary.csv     # picks the better model
                │                           #   per target
                ├── <name>_random_forest.joblib
                └── <name>_xgboost.joblib
            (one joblib pair per trained name; only the requested
            name's pair + the summary are needed for a call).
        targets: which target column(s) to return, as a list of
            y-column names; None (default) = all of the spec's
            y_columns. Possible values per name:
            'inter_step_power'  -> ['inter_step_gap_power(w)']
            'dummy_step_power'  -> ['step_power(w)']
            'step_errors_busy'  -> ['time_pct_err', 'energy_pct_err']
                (any sublist works, e.g. ['energy_pct_err'] alone).
            Each target independently uses whichever saved model
            (random forest or xgboost) had the smaller tuning error
            for it.

    Returns:
        list of lists, [n_samples][len(targets)] — predictions per
        sample, in the given targets order. E.g. for
        name='step_errors_busy' with the default targets and 2 samples:
            [[41.4, 91.0],     # sample 0: time_pct_err, energy_pct_err
             [-6.5, -32.3]]    # sample 1

    Examples:
        folder = ".../additional_regressor_data/regressors"

        # 1. inter_step_power: gap power from (previous step power,
        #    gap duration) — two hand-written samples
        rows = predict_additional(
            "inter_step_power",
            [[118.4, 608.0],       # 118.4 W prev step, 608 us gap
             [270.0, 2_000_000.0]],  # 270 W prev step, 2 s gap
            folder)
        # -> [[118.1], [96.3]]  (one gap-power value per sample)

        # 2. dummy_step_power on a numpy array
        import numpy as np
        X = np.array([[274.5, 11075.0]])   # ambient W, step_time us
        rows = predict_additional("dummy_step_power", X, folder)
        dummy_power_w = rows[0][0]

        # 3. step_errors_busy straight from an extractor DataFrame
        #    (columns already match the spec's x_columns)
        import data_extractors
        frame = data_extractors.step_errors_busy(profile_dir, replay_dir)
        X = frame[REGRESSOR_SPECS["step_errors_busy"]["x_columns"]].values
        rows = predict_additional("step_errors_busy", X, folder)
        # rows[i] == [time_pct_err, energy_pct_err] for frame row i

        # 4. same, but only the energy error
        rows = predict_additional("step_errors_busy", X, folder,
                                  targets=["energy_pct_err"])
        # rows[i] == [energy_pct_err]
    """
    spec = REGRESSOR_SPECS[name]
    return predict(X, regressor_folder, name,
                   targets or list(spec["y_columns"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--regressor-folder", required=True,
                        help="folder with tunning_summary.csv + .joblibs "
                             "(the training run's <output_folder>/regressors)")
    parser.add_argument("--name", required=True,
                        choices=list(REGRESSOR_SPECS))
    parser.add_argument("--input-csv", required=True,
                        help="rows carrying the spec's x_columns")
    parser.add_argument("--output-csv", default=None,
                        help="default: <input>_predicted.csv")
    args = parser.parse_args()

    spec = REGRESSOR_SPECS[args.name]
    frame = pd.read_csv(args.input_csv)
    X = frame[spec["x_columns"]].values
    rows = predict(X, args.regressor_folder, args.name,
                   list(spec["y_columns"]))
    for index, target in enumerate(spec["y_columns"]):
        frame[f"predicted_{target}"] = [r[index] for r in rows]

    output_csv = args.output_csv or (
        os.path.splitext(args.input_csv)[0] + "_predicted.csv")
    frame.to_csv(output_csv, index=False)
    print(f"{args.name}: {len(frame)} rows -> {output_csv}")
    print(frame.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
