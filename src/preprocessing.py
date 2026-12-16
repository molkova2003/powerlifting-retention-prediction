"""Fold-fitted preprocessing shared by all models.

DOTS formula: Tim Konertz; OpenPowerlifting implementation:
https://gitlab.com/openpowerlifting/opl-data/-/blob/main/crates/coefficients/src/dots.rs
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from config import FEATURES, NUMERIC, CATEGORICAL, AUXILIARY, TARGET, GROUP


def calculate_dots(total, bodyweight, sex):
    """
    Calculate DOTS when a valid total is available but
    the recorded DOTS score is missing.
    """

    if pd.isna(total) or pd.isna(bodyweight):
        return np.nan

    if total <= 0 or bodyweight <= 0:
        return np.nan

    if sex == "M":

        weight = np.clip(bodyweight, 40, 210)

        a = -307.75076
        b = 24.0900756
        c = -0.1918759221
        d = 0.0007391293
        e = -0.000001093

    elif sex == "F":

        weight = np.clip(bodyweight, 40, 150)

        a = -57.96288
        b = 13.6175032
        c = -0.1126655495
        d = 0.0005158568
        e = -0.0000010706

    else:
        return np.nan

    denominator = (
        a
        + b * weight
        + c * weight ** 2
        + d * weight ** 3
        + e * weight ** 4
    )

    if denominator <= 0:
        return np.nan

    return 500 * total / denominator



class PowerliftingImputer(BaseEstimator, TransformerMixin):
    """Learn population statistics from the training fold; reuse them on new rows."""

    def fit(self, X, y=None):
        self.age_by_sex_ = X.groupby("Sex")["Age"].median()
        self.age_median_ = X["Age"].median()

        known_class = X.loc[X["WeightClassKg"] != "Unknown"]
        self.bodyweight_by_class_ = known_class.groupby(
            ["Sex", "WeightClassKg"]
        )["BodyweightKg"].median()
        self.bodyweight_by_sex_ = X.groupby("Sex")["BodyweightKg"].median()
        self.bodyweight_median_ = X["BodyweightKg"].median()
        self.attempt_median_ = X["attempt_success_rate"].median()
        self.dots_median_ = X.loc[X["Dots"] > 0, "Dots"].median()
        return self

    def transform(self, X):
        X = X.copy()
        # Historical age estimates have already been applied in the data builder.
        X["Age"] = X["Age"].fillna(X["Sex"].map(self.age_by_sex_))
        X["Age"] = X["Age"].fillna(self.age_median_)

        # Weight class and sex, earlier recorded bodyweight, sex median,
        # and finally the overall training median (in that order).
        keys = pd.MultiIndex.from_frame(X[["Sex", "WeightClassKg"]])
        class_medians = pd.Series(
            self.bodyweight_by_class_.reindex(keys).to_numpy(), index=X.index
        )
        X["BodyweightKg"] = X["BodyweightKg"].fillna(class_medians)
        X["BodyweightKg"] = X["BodyweightKg"].fillna(X["previous_bodyweight"])
        X["BodyweightKg"] = X["BodyweightKg"].fillna(X["Sex"].map(self.bodyweight_by_sex_))
        X["BodyweightKg"] = X["BodyweightKg"].fillna(self.bodyweight_median_)

        # Unscored totals were set to zero earlier. Recalculate remaining
        # missing DOTS using the imputed bodyweight; use the positive-score
        # training median only if calculation is impossible.
        missing = X["Dots"].isna()
        if missing.any():
            X.loc[missing, "Dots"] = X.loc[missing].apply(
                lambda row: calculate_dots(row["TotalKg"], row["BodyweightKg"], row["Sex"]),
                axis=1,
            )
        X["Dots"] = X["Dots"].fillna(self.dots_median_)
        X["attempt_success_rate"] = X["attempt_success_rate"].fillna(self.attempt_median_)

        if X[FEATURES].isna().any().any():
            raise ValueError(f"Missing predictors after imputation: {X[FEATURES].isna().sum()}")
        # Imputation auxiliaries are intentionally excluded from the model.
        return X[FEATURES]


def model_inputs(data):
    """Keep only predictors and imputation auxiliaries; IDs stay separate."""
    X = data[FEATURES + AUXILIARY].copy()
    for col in CATEGORICAL + ["WeightClassKg"]:
        X[col] = X[col].fillna("Unknown").astype(str)
    return X, data[TARGET], data[GROUP]


def build_preprocessor():
    """Create a fresh pipeline for logistic regression and gradient descent."""
    columns = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL),
    ])
    return Pipeline([("imputer", PowerliftingImputer()), ("columns", columns)])
