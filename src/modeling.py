"""Shared grouped CV, library logistic models, tuning, and metrics."""

import inspect
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_validate, GridSearchCV
from sklearn.pipeline import Pipeline

from config import SEED, N_FOLDS, SCORING, RESULTS
from preprocessing import build_preprocessor
from naive_bayes import build_nb_model, NB_GRID, bin_details

RIDGE_ALPHAS = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
# The recorded environment uses alpha. C is its reciprocal in older versions.
USES_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def library_logistic(alpha=0.0):
    """Same LBFGS configuration as the original experiment."""
    penalty = {"alpha": alpha} if USES_ALPHA else {"C": np.inf if alpha == 0 else 1 / alpha}
    return LogisticRegression(**penalty, solver="lbfgs", max_iter=500, tol=1e-4)


def logistic_pipeline(alpha=0.0):
    return Pipeline([
        ("preprocessor", build_preprocessor()), ("model", library_logistic(alpha))
    ])


def build_cv_folds(X, y, groups):
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    folds = list(splitter.split(X, y, groups))
    audit = []
    for i, (tr, va) in enumerate(folds, start=1):
        tr_groups, va_groups = set(groups.iloc[tr]), set(groups.iloc[va])
        assert not tr_groups & va_groups
        audit.append({
            "fold": i, "train_rows": len(tr), "validation_rows": len(va),
            "validation_lifters": len(va_groups), "return_rate": y.iloc[va].mean(),
            "lifter_overlap": 0,
        })
    table = pd.DataFrame(audit)
    print("\n=== GROUPED CROSS-VALIDATION ===\n", table.to_string(index=False))
    table.to_csv(RESULTS / "cv_folds.csv", index=False)
    return folds


def prediction_metrics(y, pred, prob):
    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
    }


def cv_summary(name, scores):
    """Fold SE is descriptive; the training partitions overlap."""
    rows = {"model": name}
    for metric in SCORING:
        validation = np.asarray(scores[f"test_{metric}"])
        rows[f"train_{metric}"] = np.mean(scores[f"train_{metric}"])
        rows[f"cv_{metric}"] = validation.mean()
        rows[f"se_{metric}"] = validation.std(ddof=1) / np.sqrt(len(validation))
    rows["cv_error"] = 1 - rows["cv_accuracy"]
    return rows


def search_scores(search):
    """Extract the chosen configuration's individual fold results."""
    return {
        f"{part}_{metric}": np.array([
            search.cv_results_[f"split{i}_{part}_{metric}"][search.best_index_]
            for i in range(search.n_splits_)
        ])
        for part in ("train", "test") for metric in SCORING
    }


def tune(model, grid, X, y, folds):
    return GridSearchCV(
        model, grid, cv=folds, scoring=SCORING, refit="f1",
        return_train_score=True, error_score="raise", n_jobs=1, verbose=1,
    ).fit(X, y)


def train_models(X, y, folds):
    """Compare baseline, ordinary logistic, ridge logistic and Naive Bayes."""
    baseline = DummyClassifier(strategy="prior")
    baseline_cv = cross_validate(
        baseline, X, y, cv=folds, scoring=SCORING,
        return_train_score=True, error_score="raise",
    )
    logistic = logistic_pipeline()
    logistic_cv = cross_validate(
        logistic, X, y, cv=folds, scoring=SCORING,
        return_train_score=True, error_score="raise",
    )
    ridge_parameter = "model__alpha" if USES_ALPHA else "model__C"
    ridge_grid = RIDGE_ALPHAS if USES_ALPHA else [1 / a for a in RIDGE_ALPHAS]
    print("\n=== TUNING RIDGE LOGISTIC REGRESSION ===")
    ridge = tune(logistic_pipeline(1.0), {ridge_parameter: ridge_grid}, X, y, folds)
    pd.DataFrame(ridge.cv_results_).to_csv(RESULTS / "ridge_grid.csv", index=False)
    print("Best ridge parameters:", ridge.best_params_)
    print("\n=== TUNING CATEGORICAL NAIVE BAYES ===")
    nb = tune(build_nb_model(), NB_GRID, X, y, folds)
    pd.DataFrame(nb.cv_results_).to_csv(RESULTS / "naive_bayes_grid.csv", index=False)
    pd.DataFrame(bin_details(nb.best_estimator_)).to_csv(
        RESULTS / "naive_bayes_bins.csv", index=False
    )
    print("Best Naive Bayes parameters:", nb.best_params_)
    models = {
        "Baseline": baseline, "Logistic": logistic,
        "Ridge": ridge.best_estimator_, "Naive Bayes": nb.best_estimator_,
    }
    scores = {
        "Baseline": baseline_cv, "Logistic": logistic_cv,
        "Ridge": search_scores(ridge), "Naive Bayes": search_scores(nb),
    }
    parameters = {"ridge": ridge.best_params_, "naive_bayes": nb.best_params_}
    return models, scores, parameters
