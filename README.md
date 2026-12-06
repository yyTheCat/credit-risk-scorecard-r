# Credit Risk Scorecard: Give Me Some Credit

A retail PD scorecard built in R (`scorecard`, `dplyr`, `glm`) using Kaggle's *Give Me Some Credit* dataset (150k borrowers, ~6.7% default rate).

**[View Full Knitted Report & Charts](./02_scorecard.md)**

---

## Validation Results (70/30 Train-Test Split)

| Metric | Train | Test | Notes |
| :--- | :---: | :---: | :--- |
| **AUC** | `0.8492` | `0.8386` | ~1% drop out-of-sample |
| **KS** | `0.5526` | `0.5214` | — |
| **Gini** | `0.6985` | `0.6772` | — |
| **Score PSI** | — | `0.0005` | `< 0.10` threshold |
| **Binomial Test (p-value)** | — | `0.2473` | `>= 0.05` (6.56% predicted PD vs. 6.69% actual) |

---

## Workflow Summary

- **Cleaning:** Dropped the row-index column and recoded invalid/placeholder values to `NA` (`age == 0`, `96`/`98` in delinquency counts, and `DebtRatio` where `MonthlyIncome` is missing or `0`) so `woebin()` groups them into dedicated `missing` bins.
- **WoE & Feature Selection:** Dropped variables with `IV < 0.02` (`NumberOfTime60.89DaysPastDueNotWorse`) and set manual cutoffs at `c(1, 2)` for `NumberRealEstateLoansOrLines` to keep WoE monotonic.
- **Model:** Fit a stepwise logistic regression (`step()`), keeping 8 predictors with positive coefficients and `GVIF < 1.4`.
- **Scorecard & Calibration:** Scaled log-odds to points (`points0 = 600`, `odds0 = 1/19`, `pdo = 50`). Checked score stability via PSI and binned test predictions into 5 risk tiers, where actual default rates rise steadily from `0.7%` (Tier 1) to `22.2%` (Tier 5).

---

## Files

- `02_scorecard.Rmd` — R Markdown script
- `02_scorecard.md` — Knitted report with WoE, ROC/KS, and PSI charts
- `02_scorecard_files/` — Rendered plot images

*Raw data (`cs-training.csv`) is not included in the repo and can be downloaded from the Kaggle Give Me Some Credit page.*
