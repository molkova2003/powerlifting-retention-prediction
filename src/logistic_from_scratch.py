"""Unregularized logistic regression using only array operations for fitting."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import THRESHOLD, SCORING, RESULTS, FIGURES
from modeling import library_logistic, prediction_metrics
from preprocessing import build_preprocessor

LEARNING_RATE = 0.5
MAX_ITER = 5000
TOL = 1e-6


class LogisticRegressionScratch:
    """Minimize mean negative log-likelihood with batch gradient descent."""

    def __init__(self, learning_rate=LEARNING_RATE, max_iter=MAX_ITER, tol=TOL):
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol

    @staticmethod
    def sigmoid(z):
        # Stable even for very large negative logits.
        return np.exp(-np.logaddexp(0, -z))

    def compute_loss(self, X, y):
        z = X @ self.coef_ + self.intercept_
        return np.mean(np.logaddexp(0, z) - y * z)

    def compute_gradient(self, X, y):
        residual = self.predict_proba(X) - y
        return (X.T @ residual) / X.shape[0], residual.mean()

    def fit(self, X, y):
        y = np.asarray(y, dtype=float).ravel()
        self.coef_ = np.zeros(X.shape[1])
        self.intercept_ = 0.0
        self.loss_history = []
        self.converged_ = False
        self.n_iter_ = 0
        for _ in range(self.max_iter):
            self.loss_history.append(self.compute_loss(X, y))
            gradient, intercept_gradient = self.compute_gradient(X, y)
            norm = np.sqrt(np.sum(gradient**2) + intercept_gradient**2)
            if norm < self.tol:
                self.converged_ = True
                break
            self.coef_ -= self.learning_rate * gradient
            self.intercept_ -= self.learning_rate * intercept_gradient
            self.n_iter_ += 1
        self.loss_history.append(self.compute_loss(X, y))
        return self

    def predict_proba(self, X):
        return self.sigmoid(X @ self.coef_ + self.intercept_)

    def predict(self, X):
        return (self.predict_proba(X) >= THRESHOLD).astype(int)


def test_against_library():
    """Small nonseparable example: check the gradient and converged predictions."""
    X = np.array([[-2., 1.], [-1., -1.], [0., 1.], [1., -1.],
                  [2., 1.], [1.5, 0.], [-0.5, 0.], [0.5, -0.5]])
    y = np.array([0, 1, 0, 0, 1, 0, 1, 1], dtype=float)
    scratch = LogisticRegressionScratch(max_iter=20000, tol=1e-10)
    scratch.fit(X, y)
    library = library_logistic().set_params(tol=1e-10).fit(X, y)
    assert scratch.converged_
    np.testing.assert_allclose(scratch.predict_proba(X), library.predict_proba(X)[:, 1],
                               atol=1e-5, rtol=0)

    # Compare the analytic gradient to centered finite differences at a
    # nonoptimal parameter vector (including the intercept).
    scratch.coef_ = np.array([0.3, -0.2])
    scratch.intercept_ = 0.1
    analytic, intercept = scratch.compute_gradient(X, y)
    point = np.r_[scratch.coef_, scratch.intercept_]
    numerical = []
    for j in range(len(point)):
        direction = np.eye(len(point))[j] * 1e-6
        losses = []
        for theta in (point + direction, point - direction):
            scratch.coef_, scratch.intercept_ = theta[:-1], theta[-1]
            losses.append(scratch.compute_loss(X, y))
        numerical.append((losses[0] - losses[1]) / (2e-6))
    np.testing.assert_allclose(np.r_[analytic, intercept], numerical, atol=1e-7)
    print("Scratch gradient and small-data library comparison passed.")


def compare_implementations(X, y, folds):
    """Use identical transformed features and splits for both optimizers."""
    scratch_scores = {f"{part}_{metric}": [] for part in ("train", "test") for metric in SCORING}
    library_scores = {key: [] for key in scratch_scores}
    histories, comparison = [], []
    for i, (tr, va) in enumerate(folds, start=1):
        preprocessor = build_preprocessor()
        train = preprocessor.fit_transform(X.iloc[tr])
        validation = preprocessor.transform(X.iloc[va])
        y_train, y_val = y.iloc[tr].to_numpy(), y.iloc[va].to_numpy()

        scratch = LogisticRegressionScratch().fit(train, y_train)
        library = library_logistic().fit(train, y_train)
        histories.append(scratch.loss_history)
        for part, matrix, target in (("train", train, y_train), ("test", validation, y_val)):
            scratch_metrics = prediction_metrics(target, scratch.predict(matrix), scratch.predict_proba(matrix))
            library_metrics = prediction_metrics(target, library.predict(matrix), library.predict_proba(matrix)[:, 1])
            for metric in SCORING:
                scratch_scores[f"{part}_{metric}"].append(scratch_metrics[metric])
                library_scores[f"{part}_{metric}"].append(library_metrics[metric])

        z = library.decision_function(train)
        library_loss = np.mean(np.logaddexp(0, z) - y_train * z)
        scratch_loss = scratch.compute_loss(train, y_train)
        grad, grad_intercept = scratch.compute_gradient(train, y_train)
        row = {
            "fold": i, "iterations": scratch.n_iter_, "converged": scratch.converged_,
            "gradient_norm": np.sqrt(np.sum(grad**2) + grad_intercept**2),
            "scratch_loss": scratch_loss, "library_loss": library_loss,
            "loss_difference": scratch_loss - library_loss,
            "mean_probability_difference": np.mean(np.abs(
                scratch.predict_proba(validation) - library.predict_proba(validation)[:, 1])),
            "prediction_agreement": np.mean(
                scratch.predict(validation) == library.predict(validation)),
        }
        comparison.append(row)
        print(f"Scratch fold {i}: loss {scratch_loss:.6f}, "
              f"gradient norm {row['gradient_norm']:.6g}, "
              f"agreement {row['prediction_agreement']:.2%}")
    details = pd.DataFrame(comparison)
    details.to_csv(RESULTS / "scratch_comparison.csv", index=False)
    pd.DataFrame({key: values for key, values in library_scores.items()}).to_csv(
        RESULTS / "scratch_library_fold_scores.csv", index=False
    )
    pd.DataFrame({f"fold_{i}": pd.Series(history) for i, history in enumerate(histories, 1)}
                 ).to_csv(RESULTS / "scratch_loss_history.csv", index_label="iteration")
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, history in enumerate(histories, 1):
        ax.plot(history, label=f"Fold {i}", linewidth=1)
    ax.set(xlabel="Gradient descent iteration", ylabel="Mean negative log-likelihood",
           title="From-scratch logistic regression")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "logistic_convergence.png", dpi=200)
    plt.close(fig)
    print(details.round(6).to_string(index=False))
    return scratch_scores


if __name__ == "__main__":
    test_against_library()
