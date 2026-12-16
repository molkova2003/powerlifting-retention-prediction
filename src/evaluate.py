"""Held-out evaluation, executed only after the training procedure is frozen."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve

from config import DATA, RESULTS, FIGURES, NUMERIC, CATEGORICAL, TARGET
from preprocessing import model_inputs, build_preprocessor
from modeling import prediction_metrics
from logistic_from_scratch import LogisticRegressionScratch


def coefficients(model, name):
    """Standardized numerical log-odds and categorical reference levels."""
    columns = model.named_steps["preprocessor"].named_steps["columns"]
    encoder = columns.named_transformers_["categorical"]
    names = NUMERIC + list(encoder.get_feature_names_out(CATEGORICAL))
    beta = model.named_steps["model"].coef_.ravel()
    with np.errstate(over="ignore"):
        odds = np.exp(beta)
    pd.DataFrame({"feature": names, "coefficient": beta, "odds_ratio": odds}).to_csv(
        RESULTS / f"{name.lower()}_coefficients.csv", index=False
    )
    pd.DataFrame({
        "feature": CATEGORICAL,
        "reference": [categories[index] if index is not None else "(none)"
                      for categories, index in zip(encoder.categories_, encoder.drop_idx_)],
    }).to_csv(RESULTS / f"{name.lower()}_references.csv", index=False)
    scaler = columns.named_transformers_["numeric"]
    pd.DataFrame({"feature": NUMERIC, "training_mean": scaler.mean_,
                  "training_sd": scaler.scale_}).to_csv(
        RESULTS / f"{name.lower()}_numerical_scales.csv", index=False
    )


def error_analysis(test, pred, prob):
    """Aggregate mistakes by feature groups; no individual lifter IDs exported."""
    error = test.copy()
    error["wrong"] = (pred != error[TARGET].to_numpy()).astype(int)
    error["confident_wrong"] = error["wrong"] & (np.abs(prob - 0.5) >= 0.4)
    error["experience"] = pd.cut(error["prior_meet_count"], [-1, 0, 1, 3, 7, np.inf])
    error["dots_band"] = pd.cut(error["Dots"], [-np.inf, 0, 200, 300, 400, 500, np.inf])
    error["age_missing"] = error["Age"].isna()
    error["attempts_missing"] = error["attempt_success_rate"].isna()
    error["age_band"] = pd.cut(error["Age"], [-np.inf, 19, 29, 39, 49, np.inf])
    for col in ["Sex", "Place", "experience", "dots_band", "age_missing",
                "attempts_missing", "age_band", "Federation", "international_meet"]:
        summary = error.groupby(col, observed=True, dropna=False).agg(
            rows=("wrong", "size"), error_rate=("wrong", "mean"),
            confident_wrong=("confident_wrong", "sum"),
            actual_return_rate=(TARGET, "mean"),
        )
        # Avoid interpreting very small groups or exporting individual records.
        summary.loc[summary["rows"] >= 50].to_csv(RESULTS / f"errors_{col}.csv")


def evaluate_test(X, y, groups, models, cv_table, preferred):
    """Refit frozen model configurations on training only, then score test once."""
    test = pd.read_csv(DATA / "test.csv")
    X_test, y_test, test_groups = model_inputs(test)
    assert not set(groups) & set(test_groups)
    rows, probabilities, matrices = [], {}, {}
    for name, model in models.items():
        fitted = clone(model).fit(X, y)
        pred, prob = fitted.predict(X_test), fitted.predict_proba(X_test)[:, 1]
        rows.append({"model": name, **prediction_metrics(y_test, pred, prob)})
        probabilities[name] = prob
        matrices[name] = confusion_matrix(y_test, pred, labels=[0, 1])
        if name in ("Logistic", "Ridge"):
            coefficients(fitted, name)
        if name == preferred:
            error_analysis(test, pred, prob)

    # The scratch model is an additional implementation comparison.
    prep = build_preprocessor()
    train_processed = prep.fit_transform(X)
    test_processed = prep.transform(X_test)
    scratch = LogisticRegressionScratch().fit(train_processed, y)
    pred, prob = scratch.predict(test_processed), scratch.predict_proba(test_processed)
    name = "Scratch"
    rows.append({"model": name, **prediction_metrics(y_test, pred, prob)})
    probabilities[name] = prob
    matrices[name] = confusion_matrix(y_test, pred, labels=[0, 1])

    metrics = pd.DataFrame(rows).rename(columns={k: f"test_{k}" for k in rows[0] if k != "model"})
    metrics["test_error"] = 1 - metrics["test_accuracy"]
    final = cv_table.merge(metrics, on="model", validate="one_to_one")
    final.to_csv(RESULTS / "final_model_comparison.csv", index=False)
    print("\n=== HELD-OUT RESULTS ===\n", final[[
        "model", "cv_f1", "se_f1", "test_f1", "test_accuracy", "test_error",
        "test_balanced_accuracy", "test_precision", "test_recall", "test_roc_auc",
    ]].round(4).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6.3, 5))
    for name, prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        auc = metrics.loc[metrics["model"] == name, "test_roc_auc"].item()
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="Held-out ROC curves")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "test_roc.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(10, 6.5))
    counts = []
    for ax, (name, cm) in zip(axes.flat, matrices.items()):
        ConfusionMatrixDisplay(cm, display_labels=[0, 1]).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
        tn, fp, fn, tp = cm.ravel()
        counts.append({"model": name, "tn": tn, "fp": fp, "fn": fn, "tp": tp})
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES / "test_confusion_matrices.png", dpi=200)
    plt.close(fig)
    pd.DataFrame(counts).to_csv(RESULTS / "test_confusion_matrices.csv", index=False)
    return final
