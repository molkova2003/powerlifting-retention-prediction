"""Construct the labeled dataset and reproduce the original lifter-level split."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from config import (
    DATA, SOURCE, SEED, TEST_FRACTION, START_DATE, RETURN_DAYS, TARGET,
    GROUP, FEATURES, AUXILIARY, ATTEMPTS, RESULTS,
)


def filter_source(raw):
    """Retain raw, full-power competition entries with usable identifiers."""
    data = raw.loc[
        (raw["Event"] == "SBD") & (raw["Equipment"] == "Raw")
    ].dropna(subset=["Name", "Date"]).copy()
    if data.empty:
        raise ValueError("No usable raw full-power entries.")
    return data


def original_split(data, cutoff):
    """Assign groups on the *original* eligible population, before the 2022 filter."""
    eligible = data.loc[data["Date"] <= cutoff]
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=TEST_FRACTION, random_state=SEED
    )
    train_idx, test_idx = next(splitter.split(eligible, groups=eligible["Name"]))
    train_names = set(eligible.iloc[train_idx]["Name"])
    test_names = set(eligible.iloc[test_idx]["Name"])
    assert not train_names & test_names
    return train_names, test_names


def competition_timeline(data):
    """One row per name/date; all history features use strictly earlier dates."""
    data = data.assign(valid_dots=data["Dots"].where(data["Dots"] > 0))
    dates = (
        data.groupby(["Name", "Date"], as_index=False, sort=False)
        .agg(
            date_dots=("valid_dots", "max"),
            date_age=("Age", "median"),
            date_bodyweight=("BodyweightKg", "median"),
        )
        .sort_values(["Name", "Date"], kind="mergesort")
        .reset_index(drop=True)
    )
    groups = dates.groupby("Name", sort=False)

    # Same-day entries cannot count as a new return or previous meet.
    next_date = groups["Date"].shift(-1)
    dates["days_to_next_meet"] = (next_date - dates["Date"]).dt.days
    dates[TARGET] = dates["days_to_next_meet"].between(1, RETURN_DAYS).astype("int8")

    dates["prior_meet_count"] = groups.cumcount()
    previous_date = groups["Date"].shift(1)
    dates["days_since_previous_meet"] = (
        (dates["Date"] - previous_date).dt.days.fillna(0)
    )
    dates["days_since_first_meet"] = (
        dates["Date"] - groups["Date"].transform("min")
    ).dt.days

    # Carry the best recorded score across meets with no valid DOTS.
    running_best = groups["date_dots"].cummax()
    running_best = running_best.groupby(dates["Name"], sort=False).ffill()
    dates["previous_best_dots"] = (
        running_best.groupby(dates["Name"], sort=False).shift(1).fillna(0)
    )

    # Estimate missing current age from the last observed earlier age.
    age_date = dates["Date"].where(dates["date_age"].notna())
    last_age_date = age_date.groupby(dates["Name"], sort=False).ffill()
    previous_age_date = last_age_date.groupby(dates["Name"], sort=False).shift(1)
    last_age = groups["date_age"].ffill()
    previous_age = last_age.groupby(dates["Name"], sort=False).shift(1)
    dates["estimated_age_from_history"] = previous_age + (
        dates["Date"] - previous_age_date
    ).dt.days / 365.25
    last_weight = groups["date_bodyweight"].ffill()
    dates["previous_bodyweight"] = (
        last_weight.groupby(dates["Name"], sort=False).shift(1)
    )
    return dates


def build_modeling_data(data, save=True):
    """Return training and test frames. Source rows retain their original order."""
    cutoff = data["Date"].max() - pd.Timedelta(days=RETURN_DAYS)
    train_names, test_names = original_split(data, cutoff)
    dates = competition_timeline(data)
    # Reproduce the original all-years feasibility audit (not used for tuning).
    # Count result rows, not just distinct name/date pairs, as in the proposal.
    initial = data.loc[data["Date"] <= cutoff, ["Name", "Date"]]
    initial = initial.merge(
        dates[["Name", "Date", "days_to_next_meet", TARGET]],
        on=["Name", "Date"], validate="many_to_one",
    )
    gaps = initial["days_to_next_meet"].dropna()
    audit = {
        "initial_eligible_rows": len(initial),
        "initial_eligible_names": initial["Name"].nunique(),
        "initial_train_names": len(train_names),
        "initial_test_names": len(test_names),
        "initial_return_730d": int(initial[TARGET].sum()),
        "initial_no_return_730d": int((1 - initial[TARGET]).sum()),
        "rows_with_observed_later_date": len(gaps),
        "median_days_to_later_date": gaps.median(),
        **{f"fraction_of_observed_returns_within_{d}d": (gaps <= d).mean()
           for d in (183, 365, 548, RETURN_DAYS)},
    }
    if save:
        RESULTS.mkdir(exist_ok=True)
        pd.Series(audit, name="value").to_csv(RESULTS / "original_scope_audit.csv")
    print("\nOriginal all-years scope (descriptive only):\n", pd.Series(audit).to_string())
    del initial
    eligible = dates.loc[dates["Date"].between(pd.Timestamp(START_DATE), cutoff)]
    history = [
        "Name", "Date", TARGET, "prior_meet_count", "days_since_previous_meet",
        "previous_best_dots", "days_since_first_meet",
        "estimated_age_from_history", "previous_bodyweight",
    ]
    model = data.merge(eligible[history], on=["Name", "Date"], how="inner",
                       sort=False, validate="many_to_one")

    # The nine usual attempts: positive = made, negative = failed,
    # zero/blank = not counted. No reported attempts means missing rate.
    attempts = model[ATTEMPTS]
    model["attempt_success_rate"] = (
        (attempts > 0).sum(axis=1)
        / ((attempts > 0) | (attempts < 0)).sum(axis=1).replace(0, np.nan)
    )
    known = model["Country"].notna() & model["MeetCountry"].notna()
    model["international_meet"] = np.select(
        [known & (model["Country"] == model["MeetCountry"]),
         known & (model["Country"] != model["MeetCountry"])],
        ["Domestic", "International"], default="Unknown",
    )
    model["Age"] = model["Age"].fillna(model["estimated_age_from_history"])
    invalid_total = model["TotalKg"].isna() | (model["TotalKg"] <= 0)
    model.loc[model["Dots"].isna() & invalid_total, "Dots"] = 0.0
    model["WeightClassKg"] = model["WeightClassKg"].fillna("Unknown")

    # Preserve the original published-name ordering in grouped CV, but do
    # not export names or meet names. These IDs are pseudonyms, not predictors.
    ids = {name: i for i, name in enumerate(sorted(train_names | test_names))}
    model[GROUP] = model["Name"].map(ids)
    assert model[GROUP].notna().all()
    train_mask = model["Name"].isin(train_names)
    test_mask = model["Name"].isin(test_names)
    assert (train_mask ^ test_mask).all()
    columns = [GROUP, "Date", TARGET] + FEATURES + AUXILIARY
    train = model.loc[train_mask, columns].reset_index(drop=True)
    test = model.loc[test_mask, columns].reset_index(drop=True)
    assert len(train) and len(test)
    assert not set(train[GROUP]) & set(test[GROUP])
    assert model[TARGET].isin([0, 1]).all()
    assert model.groupby([GROUP, "Date"])[TARGET].nunique().max() == 1

    print(f"Latest source date: {data['Date'].max():%Y-%m-%d}")
    print(f"Prediction window: {START_DATE} through {cutoff:%Y-%m-%d}")
    print(f"Modeling records: {len(model):,}; lifters: {model[GROUP].nunique():,}")
    print(f"Training: {len(train):,} rows, {train[GROUP].nunique():,} lifters")
    print(f"Test: {len(test):,} rows, {test[GROUP].nunique():,} lifters")
    print("Lifter overlap: 0")
    if save:
        DATA.mkdir(exist_ok=True)
        model[columns].to_csv(DATA / "modeling_data.csv", index=False)
        train.to_csv(DATA / "train.csv", index=False)
        test.to_csv(DATA / "test.csv", index=False)
        # Read back exactly as in the original modeling scripts; this also
        # preserves the CSV float/category parsing used in the reported CV.
        train = pd.read_csv(DATA / "train.csv")
        test = None  # Test predictors and outcomes are read only in final evaluation.
    return train, test


if __name__ == "__main__":
    raw = pd.read_csv(SOURCE, low_memory=False)
    raw["Date"] = pd.to_datetime(raw["Date"], errors="coerce")
    build_modeling_data(filter_source(raw))
