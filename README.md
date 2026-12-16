# Predicting Powerlifters' Return to Competition

**Daria Molkova | Graduate machine learning course project | December 2026**

Can competition history and meet-day characteristics predict whether a powerlifter will compete again within 730 days?

This project compares standard and L2-regularized logistic regression, categorical Naive Bayes, and a NumPy-based logistic regression implementation on OpenIPF competition records. It emphasizes group-aware validation, leakage prevention, interpretable models, and reproducible evaluation.

## Results

| Model | 5-fold CV F1 | Test F1 | Test accuracy | Test ROC-AUC |
|---|---:|---:|---:|---:|
| Majority baseline | 0.8081 | 0.8062 | 67.53% | 0.5000 |
| Logistic regression | 0.8125 | 0.8084 | 70.90% | 0.7109 |
| **Ridge logistic regression** | **0.8131** | 0.8086 | 70.87% | 0.7116 |
| Categorical Naive Bayes | 0.7929 | 0.7883 | 69.58% | 0.6931 |
| NumPy logistic regression | 0.8127 | 0.8088 | 70.87% | 0.7111 |

Ridge logistic regression (alpha = 10) was selected using cross-validation F1, not test performance. Its held-out accuracy improved by 3.34 percentage points over the majority baseline, a **10.3% relative reduction in classification error**. However, its F1 improvement was small and its specificity was only 28.71%; predicting non-returners remains challenging.

![Held-out ROC curves for the five compared models](figures/test_roc.png)

[Full model comparison](results/final_model_comparison.csv) · [Confusion matrices](figures/test_confusion_matrices.png) · [Reviewed project report (PDF)](powerlifting_report_review.pdf)

## Data and methodology

- Started with a dated OpenIPF extract containing 1,540,272 competition result rows; constructed 154,112 eligible result rows from 71,473 distinct published lifter identities.
- Defined the target as another recorded raw, full-power OpenIPF competition within 730 days. Prediction dates span January 2022 through November 2024, with follow-up available in the November 2026 snapshot.
- Constructed 13 predictors using meet characteristics and strictly past competition history.
- Used an athlete-disjoint 80/20 train/test split and five stratified group cross-validation folds; all preprocessing was fitted within the training folds.
- Tuned ridge regularization and Naive Bayes discretization using cross-validation F1; held-out results use a fixed 0.5 threshold.
- Compared a NumPy gradient-descent implementation against the corresponding scikit-learn model, obtaining approximately 98.1% average validation prediction agreement. The scratch optimizer did not reach its convergence tolerance within its iteration budget.

| Split | Result rows | Lifter IDs | Positive labels |
|---|---:|---:|---:|
| Train | 123,814 | 57,339 | 83,951 |
| Test | 30,298 | 14,134 | 20,461 |

## Repository structure

| Path | Purpose |
|---|---|
| `src/main.py` | Experiment entry point |
| `src/config.py` | Feature definitions, paths, and settings |
| `src/build_modeling_data.py` | Target construction, history features, and group split |
| `src/data_analysis.py` | Source audit, training EDA, and multicollinearity analysis |
| `src/preprocessing.py` | Fold-fitted imputation and encoding |
| `src/modeling.py` | Baseline, logistic regression, ridge regression, and cross-validation |
| `src/naive_bayes.py` | Discretized categorical Naive Bayes |
| `src/logistic_from_scratch.py` | Gradient descent, finite-difference checks, and comparison with scikit-learn |
| `src/evaluate.py` | Held-out metrics, odds ratios, and error analysis |
| `results/` | Saved aggregate evaluation, audit, and optimization outputs |
| `figures/` | Original experimental figures |
| `data/README.md` | Dataset provenance and reproduction instructions |

## Reproduce

The original evaluated environment used Python 3.13. From the repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Obtain the exact original data snapshot described in [data/README.md](data/README.md) and place it in `data/`. Then:

```bash
python src/main.py --evaluate-test
```

If you already have the original generated train/test CSVs in `data/`, skip raw data construction:

```bash
python src/main.py --use-split --evaluate-test
```

Both commands regenerate experiment outputs. Omit `--evaluate-test` for training-only development. Random seed: 42. Exact replication requires the original snapshot or original processed splits; neither dataset is distributed with this public repository. The current data service extract may differ. The saved aggregate results can be inspected without obtaining the data.

## Limitations

The label measures **recorded return to competition within the source dataset**, not a lifter's decision to leave the sport. Competitions outside the included scope may be missed. Positive labels are common, so the high majority-baseline F1 and relatively low specificity are important context. Results are for an athlete-disjoint held-out split from this dataset, not an independent prospective cohort.

## Provenance

Competition data: [OpenPowerlifting Data Service](https://data.openpowerlifting.org/). See the data documentation for the snapshot and checksum.

This is a graduate course project developed with AI assistance. The repository preserves the project code and experimental outputs from the completed study; the PDF is the saved reviewed report. The public package excludes athlete-level files and private download links.
