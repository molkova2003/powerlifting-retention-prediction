"""Run all analyses in order. Test scoring is opt-in until development is frozen."""

import argparse
import hashlib
import json
import time

import matplotlib
matplotlib.use("Agg")  # Save figures without opening interactive windows.
import pandas as pd

from config import DATA, SOURCE, FIGURES, RESULTS, FEATURES, AUXILIARY, GROUP, TARGET
from build_modeling_data import filter_source, build_modeling_data
from data_analysis import audit_source, analyze_training
from preprocessing import model_inputs
from modeling import build_cv_folds, train_models, cv_summary
from logistic_from_scratch import test_against_library, compare_implementations
from evaluate import evaluate_test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate-test", action="store_true",
                        help="After freezing choices, report held-out test performance.")
    parser.add_argument("--use-split", action="store_true",
                        help="Use existing data/train.csv and data/test.csv; skip the source audit and dataset construction.")
    args = parser.parse_args()
    start = time.perf_counter()
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    if args.use_split:
        # The supplied files must come from the final dataset builder, not
        # from the earlier exploratory experiments. Do not read test here.
        train_path = DATA / "train.csv"
        if not train_path.exists():
            raise FileNotFoundError(f"Expected {train_path}. See data/README.md.")
        if args.evaluate_test and not (DATA / "test.csv").exists():
            raise FileNotFoundError("Expected data/test.csv for final evaluation.")
        train = pd.read_csv(train_path)
        required = {GROUP, "Date", TARGET, *FEATURES, *AUXILIARY}
        missing = sorted(required - set(train.columns))
        if missing:
            raise ValueError(f"Training CSV missing columns: {missing}")
        if train[GROUP].isna().any() or not train[TARGET].isin([0, 1]).all():
            raise ValueError("Training CSV must contain valid lifter IDs and binary labels.")
        print("Using supplied training split; source audit and dataset construction skipped.")
    else:
        if not SOURCE.exists():
            raise FileNotFoundError(f"Expected {SOURCE}. See data/README.md for acquisition.")
        with SOURCE.open("rb") as stream:
            sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        (RESULTS / "source_sha256.txt").write_text(f"{sha256}  {SOURCE.name}\n")

        raw = pd.read_csv(SOURCE, low_memory=False)
        raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
        data = filter_source(raw)
        audit_source(raw, data)
        del raw
        train, _ = build_modeling_data(data)
        del data
    print(f"Final predictors: {len(FEATURES)}")
    if (len(train) != 123814 or train["return_24m"].sum() != 83951
            or train["lifter_id"].nunique() != 57339):
        print("WARNING: training row/label counts differ from the original experiment. "
              "Check the extract and split before interpreting results.")
        if args.evaluate_test:
            raise RuntimeError("Verify training data before evaluating the test set.")
    analyze_training(train)
    X, y, groups = model_inputs(train)
    folds = build_cv_folds(X, y, groups)
    models, scores, parameters = train_models(X, y, folds)
    test_against_library()
    scores["Scratch"] = compare_implementations(X, y, folds)
    for name, result in scores.items():
        columns = {key: val for key, val in result.items()
                   if key.startswith(("train_", "test_")) and key != "fit_time" and key != "score_time"}
        pd.DataFrame(columns).to_csv(
            RESULTS / f"cv_{name.lower().replace(' ', '_')}_scores.csv", index=False
        )
    table = pd.DataFrame([cv_summary(name, score) for name, score in scores.items()])
    table.to_csv(RESULTS / "cv_model_comparison.csv", index=False)
    print("\n=== CV MODEL COMPARISON ===\n", table[[
        "model", "train_f1", "cv_f1", "se_f1", "cv_accuracy", "cv_balanced_accuracy",
        "cv_precision", "cv_recall", "cv_roc_auc",
    ]].round(6).to_string(index=False))

    # The preferred model is chosen by CV F1 among the three learned library
    # classifiers. Scratch is a verification; baseline is the benchmark.
    eligible = table.loc[table["model"].isin(["Logistic", "Ridge", "Naive Bayes"])]
    preferred = str(eligible.loc[eligible["cv_f1"].idxmax(), "model"])
    parameters["preferred_by_cv_f1"] = preferred
    (RESULTS / "selected_models.json").write_text(json.dumps(parameters, indent=2) + "\n")
    print("Preferred by CV F1:", preferred)
    if args.evaluate_test:
        evaluate_test(X, y, groups, models, table, preferred)
    else:
        print("Development only: no held-out predictions or performance were computed.")
    print(f"Finished in {(time.perf_counter()-start)/60:.1f} minutes.")


if __name__ == "__main__":
    main()
