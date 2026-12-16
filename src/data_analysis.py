"""Source audit and training-only exploratory figures for the report."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from config import FIGURES, RESULTS, FEATURES, NUMERIC, CATEGORICAL, GROUP, TARGET
from preprocessing import PowerliftingImputer, model_inputs


def audit_source(raw, data):
    """Summarize the extract and potential (not confirmed) name collisions."""
    print("\n=== SOURCE DATA AUDIT ===")
    print(f"Raw dimensions: {raw.shape}; filtered dimensions: {data.shape}")
    print(f"Dates: {data['Date'].min():%Y-%m-%d} to {data['Date'].max():%Y-%m-%d}")
    print("Event counts:\n", raw["Event"].value_counts().to_string())
    print("Equipment counts:\n", raw["Equipment"].value_counts().to_string())
    counts = data.groupby("Name").size()
    print(f"Published names: {len(counts):,}; one result row: {(counts == 1).mean():.2%}")
    print("Records per published name:\n", counts.describe().to_string())

    suffixed = data["Name"].str.contains(r" #\d+$", na=False)
    group_cols = ["Name", "Sex", "Date", "MeetName"]
    unsuffixed = data.loc[~suffixed]
    variation = unsuffixed.groupby(group_cols, dropna=False)[
        ["BodyweightKg", "BirthYearClass"]
    ].nunique()
    flagged = variation.gt(1).any(axis=1)
    names = variation.index.get_level_values("Name")[flagged].unique()
    summary = {
        "raw_rows": len(raw),
        "raw_columns": raw.shape[1],
        "filtered_rows": len(data),
        "filtered_names": len(counts),
        "fraction_names_with_one_record": float((counts == 1).mean()),
        "numbered_name_rows": int(suffixed.sum()),
        "numbered_names": data.loc[suffixed, "Name"].nunique(),
        "exact_duplicate_rows": int(data.duplicated().sum()),
        "same_meet_repeated_groups": int((data.groupby(group_cols).size() > 1).sum()),
        "flagged_name_date_meet_groups": int(flagged.sum()),
        "flagged_distinct_names": len(names),
        "rows_belonging_to_flagged_names": int(data["Name"].isin(names).sum()),
        "cross_sex_names": int((data.groupby("Name")["Sex"].nunique() > 1).sum()),
    }
    pd.Series(summary, name="value").to_csv(RESULTS / "source_audit.csv")
    print(pd.Series(summary).to_string())
    print("Identity flags are not confirmed errors. No identities were manually merged.")


def rate_table(frame, column, bins=None):
    values = frame[column] if bins is None else pd.cut(frame[column], bins=bins)
    return frame.groupby(values, observed=True)[TARGET].agg(
        records="size", return_rate="mean"
    )


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def analyze_training(train):
    """Describe response, missingness, and associations using training data only."""
    print("\n=== TRAINING DATA ANALYSIS ===")
    print(f"Rows: {len(train):,}, lifters: {train[GROUP].nunique():,}")
    counts = train[TARGET].value_counts().sort_index()
    print(counts.to_string())
    counts.rename("records").to_csv(RESULTS / "training_response.csv")

    missing = []
    for col in FEATURES:
        mask = train[col].isna()
        missing.append({
            "feature": col, "missing_count": int(mask.sum()),
            "missing_pct": 100 * mask.mean(),
            "return_rate_missing": train.loc[mask, TARGET].mean(),
            "return_rate_observed": train.loc[~mask, TARGET].mean(),
        })
    missing = pd.DataFrame(missing).sort_values("missing_pct", ascending=False)
    missing.to_csv(RESULTS / "training_missingness.csv", index=False)
    print(missing.round(4).to_string(index=False))

    # This full-training fit is strictly descriptive. CV creates fresh imputers.
    X, y, _ = model_inputs(train)
    imputed = PowerliftingImputer().fit_transform(X)
    diagnostic = imputed.copy()
    diagnostic[TARGET] = y
    numeric = imputed[NUMERIC]
    correlation = numeric.corr()
    correlation.to_csv(RESULTS / "correlation_matrix.csv")
    vif = []
    for col in NUMERIC:
        others = numeric.drop(columns=col)
        r2 = LinearRegression().fit(others, numeric[col]).score(others, numeric[col])
        vif.append({"feature": col, "r_squared": r2,
                    "vif": np.inf if np.isclose(r2, 1, atol=1e-12, rtol=0) else 1 / (1-r2)})
    vif = pd.DataFrame(vif).sort_values("vif", ascending=False)
    vif.to_csv(RESULTS / "vif.csv", index=False)
    print("\nNumerical VIFs:\n", vif.round(4).to_string(index=False))

    # Save associations for all candidate inputs; categorical rates are descriptive
    # and may be unstable for small categories.
    pd.DataFrame({"correlation_with_return": diagnostic[NUMERIC + [TARGET]]
                  .corr()[TARGET].drop(TARGET)}).to_csv(RESULTS / "numeric_associations.csv")
    for col in CATEGORICAL:
        rate_table(diagnostic, col).to_csv(RESULTS / f"association_{col}.csv")

    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    ax.bar(["No observed return", "Observed return"], counts.reindex([0, 1], fill_value=0),
           color=["#a5aab1", "#315e84"])
    ax.set_ylabel("Training result rows")
    ax.set_title("Return within 730 days")
    save_plot(fig, "training_response.png")

    # Fixed, interpretable bins for descriptive plots, not Naive Bayes training.
    experience = pd.cut(train["prior_meet_count"], [-1, 0, 1, 3, 7, np.inf],
                        labels=["0", "1", "2–3", "4–7", "8+"])
    dots = pd.cut(train["Dots"], [-np.inf, 0, 200, 300, 400, 500, np.inf],
                  labels=["0", "1–200", "201–300", "301–400", "401–500", "501+"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    for ax, values, title, xlabel in [
        (axes[0], experience, "Competition history", "Prior observed dates"),
        (axes[1], dots, "Current performance", "Recorded DOTS range"),
    ]:
        summary = rate_table(train.assign(bin=values), "bin")
        summary.to_csv(RESULTS / f"association_{xlabel.split()[0].lower()}.csv")
        ax.bar(summary.index.astype(str), summary["return_rate"], color="#315e84")
        ax.axhline(y.mean(), linestyle="--", color="#777", label="Training return rate")
        ax.set(title=title, xlabel=xlabel, ylim=(0, 1))
        ax.tick_params(axis="x", rotation=25)
    axes[0].set_ylabel("Observed return fraction")
    axes[1].legend(fontsize=8)
    save_plot(fig, "training_associations.png")

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(NUMERIC)), NUMERIC, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(NUMERIC)), NUMERIC, fontsize=8)
    for i in range(len(NUMERIC)):
        for j in range(len(NUMERIC)):
            ax.text(j, i, f"{correlation.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, label="Pearson r")
    ax.set_title("Imputed numerical predictors: training data")
    save_plot(fig, "correlation_matrix.png")
