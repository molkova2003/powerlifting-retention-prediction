"""Categorical Naive Bayes with fold-fitted numerical discretization."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import CategoricalNB

from config import NUMERIC, CATEGORICAL, SEED
from preprocessing import PowerliftingImputer

ALPHA = 1.0
BIN_PARAMETER = "preprocessor__columns__numeric__discretizer__n_bins"
STRATEGY_PARAMETER = "preprocessor__columns__numeric__discretizer__strategy"
NB_GRID = {
    BIN_PARAMETER: [3, 5, 10, 15, 20],
    STRATEGY_PARAMETER: ["uniform", "quantile", "kmeans"],
}


def shift_categories(X):
    """
    Reserve category zero for previously unseen categories.

    Unknown categories -> 0
    Known categories   -> 1, 2, 3, ...

    CategoricalNB requires nonnegative integer inputs.
    """

    return (X + 1).astype(np.int64)



def build_nb_preprocessor():

    # Discretize numerical predictors because categorical
    # Naive Bayes requires discrete categories.
    #
    # The initial values are placeholders that will be
    # replaced by the grid search.
    #
    # Bin boundaries are fitted independently within
    # each training fold to prevent data leakage.

    numeric_pipeline = Pipeline([
        ("discretizer", KBinsDiscretizer(
            n_bins=5,
            encode="ordinal",
            strategy="quantile",
            subsample=None,
            quantile_method="averaged_inverted_cdf",
            random_state=SEED
        ))
    ])

    # Ordinal encoding assigns an integer to each category.
    # These integers identify categories rather than
    # representing numerical relationships.

    categorical_pipeline = Pipeline([
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.int64
        )),
        ("shift", FunctionTransformer(
            shift_categories
        ))
    ])

    column_preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC),
        ("categorical", categorical_pipeline,
         CATEGORICAL)
    ])

    # Reuse the same imputation procedure as logistic
    # regression for a consistent model comparison.

    preprocessor = Pipeline([
        ("imputer", PowerliftingImputer()),
        ("columns", column_preprocessor)
    ])

    return preprocessor



def build_nb_model():

    # Laplace smoothing prevents unobserved categories
    # from receiving zero conditional probability.
    #
    # Smoothing remains fixed so that the experiment
    # isolates the effect of discretization.

    nb_pipeline = Pipeline([
        ("preprocessor", build_nb_preprocessor()),
        ("model", CategoricalNB(
            alpha=ALPHA,
            fit_prior=True
        ))
    ])

    return nb_pipeline


def bin_details(model):
    """Report actual bin edges after fitting the final training model."""
    discretizer = (
        model.named_steps["preprocessor"].named_steps["columns"]
        .named_transformers_["numeric"].named_steps["discretizer"]
    )
    return [
        {"feature": feature, "effective_bins": count,
         "edges": ", ".join(f"{edge:.8g}" for edge in edges)}
        for feature, count, edges in zip(
            NUMERIC, discretizer.n_bins_, discretizer.bin_edges_
        )
    ]
