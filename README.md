# Telco Customer Churn — Revenue-Aware Retention Scoring

Ranks subscribers by churn probability using a `scikit-learn` `LogisticRegression` pipeline (`artifacts/churn_logreg.joblib`) to allocate a retention budget toward net retained revenue rather than accuracy.

## Setup & Split
- **Dataset:** Kaggle `blastchar/telco-customer-churn` (7,043 rows; `TotalCharges` coerced to numeric and median-imputed inside `ColumnTransformer`).
- **Split:** Stratified 70% train / 15% validation / 15% test; top-`k%` outreach cutoff locked on validation before single test evaluation.

## Results & Calibration
Selected `LogisticRegression` over `HistGradientBoostingClassifier` for validation performance, calibration, and interpretability.

| Split | PR-AUC | Brier Score | Log Loss |
| --- | --- | --- | --- |
| Validation (`X_val`) | `<VAL_PR_AUC>` | `<VAL_BRIER>` | `<VAL_LOGLOSS>` |
| Test (`X_test`) | `<TEST_PR_AUC>` | `<TEST_BRIER>` | `<TEST_LOGLOSS>` |

![Validation Reliability Curve](artifacts/calibration_curve.png)

## Outreach Policy

```text
Net Retained Revenue = sum_{i in top-k}(p_i * r_save * m_i * H) - (N_k * c_offer)
```
`p_i`: churn probability, `m_i`: `MonthlyCharges`, `H`: horizon (months), `r_save`: assumed save rate, `N_k`: contacted users, `c_offer`: outreach cost.

- **Locked cutoff:** Top `<K>%` (`<N_USERS>` users) -> Est. test net retained revenue: `$<TEST_NET_REV>`
- **Artifacts:** `artifacts/retention_outreach_list.csv` | `artifacts/churn_logreg.joblib`

## Key Drivers
Odds ratios (`exp(coef)`) from `LogisticRegression` show which features are associated with higher (`> 1`) or lower (`< 1`) churn odds—not proven causation.

- **Higher risk (`> 1`):** Features more common among churners relative to the baseline (e.g., month-to-month contracts or higher `MonthlyCharges`, given other features).
- **Lower risk (`< 1`):** Features linked to retention (e.g., longer `tenure`, multi-year contracts, or add-on services).
- **Caveat:** Numeric features are standardized (1-SD move) and correlated columns like `tenure`, `MonthlyCharges`, and `TotalCharges` can share weight.

![Strongest Churn Drivers](artifacts/top_odds_ratios.png)
