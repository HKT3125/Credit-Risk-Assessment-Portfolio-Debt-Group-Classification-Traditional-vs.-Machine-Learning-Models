# Commercial Banking Credit Risk Rating: Traditional vs. Machine Learning Models

![Python](https://img.shields.io/badge/Python-3.11%2B-1B365D?style=flat-square&logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Multi--Class-0D6E7A?style=flat-square)
![SHAP](https://img.shields.io/badge/Explainability-TreeSHAP-2B6CB0?style=flat-square)
![Governance](https://img.shields.io/badge/Drift%20Audit-PSI-C53030?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-4A5568?style=flat-square)

An end-to-end credit risk rating study built on real commercial banking loan portfolios in Vietnam (`27,001` historical loans for model development and `25,000` unlabelled out-of-sample loans for scoring and stability auditing).

Rather than stopping at model accuracy, this project walks through the full risk-modeling workflow: auditing raw data quality across both historical and scoring files, testing explicit credit hypotheses with statistical evidence, fixing cross-validation data leakage, explaining model behavior with SHAP, and auditing out-of-sample covariate shift before making deployment recommendations.

**Quick Links:**
- [Executed Analysis Notebook](notebooks/credit_risk_assessment_pipeline.ipynb)
- [Full Executive Report (PDF)](reports/Credit_Risk_Assessment_Report.pdf) | [Word Version (.docx)](reports/Credit_Risk_Assessment_Report.docx)
- [Data Dictionary](data/README.md)
- [Out-of-Sample Predictions (25,000 rows)](outputs/OOS_Predictions.csv)

---

## 1. Business Problem

Under State Bank of Vietnam (SBV) Circular 11/2021/TT-NHNN (aligned with Basel II and IFRS 9), commercial banks classify active loans into five ordered debt groups:

| Debt Group | Regulatory Tier | Specific Provision Rate |
|---|---|---:|
| Group 1 | Standard (Performing) | `0.000%` |
| Group 2 | Special Mention | `5.000%` |
| Group 3 | Substandard (NPL) | `20.000%` |
| Group 4 | Doubtful (NPL) | `50.000%` |
| Group 5 | Loss (NPL) | `100.000%` |

Banks also track two target labels:
- **`NHOMNO`**: Internal debt group assigned to the individual facility.
- **`NHOMNOMOI`**: Reclassified regulatory debt group after applying cross-facility and National Credit Information Center (CIC) strictest-group rules. In our cleaned training set (`26,949` loans), `456` facilities (`1.692%`) are downgraded from `NHOMNO` to a worse `NHOMNOMOI`, while `0` facilities (`0.000%`) improve.

Late detection of Non-Performing Loans (Groups 3–5) or unexpected CIC downgrades forces abrupt provisioning charges (`20.000%` to `100.000%`) and puts direct pressure on earnings and Capital Adequacy Ratio (CAR). Manual loan grading cannot keep pace with tens of thousands of active accounts, yet deploying an automated scorecard without checking data parity and portfolio drift introduces a different risk: silent, large-scale misclassification.

---

## 2. Key Findings

### Loan structure outweighs demographics, and risk flips sign across products
- Balance amortization state (`BAL_STATE`, Cramér's V = `0.472`, `p < 0.001`) and major loan segment (`MJACCTTYPCD`, Cramér's V = `0.391`, `p < 0.001`) show more than 12 times stronger statistical association with `NHOMNO` than borrower gender (`SEX`, Cramér's V = `0.031`) or customer type (`LOAIKH`, Cramér's V = `0.039`).
- Loans whose current balance still equals disbursed principal (`Equal_Base`, `n = 2,476`) carry an `89.297%` NPL share (`75.242%` in Group 5), compared with `13.693%` NPL for partially amortized loans (`Below_Base`) and `3.683%` NPL for `Over_Base` accounts (predominantly active revolving credit cards).
- Short-term credit behaves in opposite ways across business lines: short-term consumer card accounts (`CNS`, `n = 14,556`) have a `4.466%` NPL rate, whereas short-term agricultural (`MTG`, `n = 1,113`) and commercial (`CML`, `n = 677`) loans in the historical extract show `97.754%` and `96.455%` NPL rates.

![Hypothesis EDA](figures/fig02_hypothesis_eda.png)

### Fixing CV leakage and adding credit-domain features materially improved generalization
In an earlier version of this workflow, SMOTE was run on the full training set before 5-fold cross-validation. Synthetic minority neighbors leaked across folds, inflating CV Macro F1 to `0.876` (Random Forest) while holdout Macro F1 sat at `0.493`. Moving partial SMOTE (`30.000%` minority ratio) strictly inside each training fold closed the CV–test gap and allowed hyperparameter search to select regularized models (`LR C = 0.1`, `RF max_depth = 20, min_samples_leaf = 3`).

Combined with domain features (`BAL_STATE`, `LOG_BAL_RATIO`, `LOG_LOAN_TERM`, `PROD_TERM`, zero-rate and residual-balance flags) and removing the duplicate `ID_TIME` column (1-to-1 with `DESC_TIME`), **Tuned XGBoost** achieved the strongest balance across all six evaluation metrics on the holdout test set (`n = 5,390`):

#### Target: `NHOMNO` (Internal Debt Group)
| Model | 5-Fold CV F1 | Accuracy | Macro F1 | ROC-AUC | Gini | QWK | NPL Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Tuned) | `0.446` | `0.802` | `0.456` | `0.865` | `0.729` | `0.781` | `0.795` |
| Random Forest (Tuned) | `0.505` | `0.883` | `0.525` | `0.895` | `0.791` | `0.863` | `0.796` |
| XGBoost (No-SMOTE Ablation) | — | `0.903` | `0.487` | `0.907` | `0.813` | `0.877` | `0.789` |
| **XGBoost (Tuned + SMOTE)** | **`0.515`** | **`0.889`** | **`0.546`** | **`0.903`** | **`0.806`** | **`0.877`** | **`0.827`** |

#### Target: `NHOMNOMOI` (Reclassified Regulatory Group)
| Model | 5-Fold CV F1 | Accuracy | Macro F1 | ROC-AUC | Gini | QWK | NPL Recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Tuned) | `0.443` | `0.800` | `0.445` | `0.843` | `0.686` | `0.772` | `0.792` |
| Random Forest (Tuned) | `0.487` | `0.874` | `0.507` | `0.871` | `0.742` | `0.852` | `0.774` |
| XGBoost (No-SMOTE Ablation) | — | `0.890` | `0.477` | `0.886` | `0.773` | `0.863` | `0.768` |
| **XGBoost (Tuned + SMOTE)** | **`0.501`** | **`0.881`** | **`0.526`** | **`0.883`** | **`0.766`** | **`0.861`** | **`0.797`** |

*Why partial SMOTE matters:* Without SMOTE, XGBoost posts higher majority-driven Accuracy (`0.903` on `NHOMNO`), but Macro F1 drops by `-0.059` (`0.546` down to `0.487`) and NPL Recall falls from `0.827` to `0.789`. In credit risk, catching high-provision defaults matters far more than shaving a point off performing-loan accuracy.

![Model Comparison](figures/fig06_model_comparison_both_targets.png)

### SHAP explains directional risk associations (and confirms why Groups 2–4 remain hard)
TreeSHAP attributions on the holdout set confirm that maturity (`LOG_LOAN_TERM`), interest rate (`LAISUAT`), balance dynamics (`LOG_BAL_RATIO`, `BAL_STATE_Equal_Base`), and account product codes (`ACCT_VS01`, `ACCT_VS02`, `ACCT_NH02`) drive most of the model's log-odds shifts. Groups 1 and 5 are cleanly separated (`NHOMNO` F1 = `0.947` and `0.881`), while intermediate Groups 2–4 remain difficult (`F1 = 0.172` to `0.394`) because regulatory transitions across Groups 2, 3, and 4 depend on recent Days Past Due windows that static contract tables do not contain.

![SHAP NHOMNO](figures/fig08_shap_nhomno.png)

### Out-of-sample governance caught 5 silent pipeline bugs and severe portfolio drift
Auditing `Out_of_sample_data126.csv` (`25,000` loans) before scoring uncovered five production-breaking data defects, all resolved in the unified feature-engineering pipeline:
1. `16` USD-denominated loans where `CURR_BAL` was in USD while `DUNO_QD` was converted at an exact implied rate of `23,175.000` VND/USD.
2. Branch IDs (`ORGNBR`, `PARENTORGNBR`) parsed as `float64` (`"12.0"`) in OOS versus `int64` (`"12"`) in Train, which previously zeroed out `100.000%` of branch indicators in `OneHotEncoder`.
3. Unstandardized `SEX` titles (`ONG`, `BA`, `MR`, `MRS`, `MS`, plus `1,271` missing values).
4. `106` records with non-positive maturity (`NGAYDENHAN <= OPEN_DATE`), handled via an explicit flag (`IS_INVALID_TERM`) and training-median imputation (`1,461.000` days) so all `25,000` rows stay aligned.
5. Unseen/rare product codes (such as `VS03`, `1,217` rows) routed cleanly through training-fitted category grouping.

More importantly, a Population Stability Index (PSI) audit revealed severe drift (`PSI >= 0.250`) on **`10` of `11`** monitored features (`CURRMIACCTTYPCD = 3.904`, `LOAN_TERM_DAYS = 2.256`, `BAL_STATE = 1.764`), while `SEX` stayed stable (`0.002`). The historical training extract reflects `2016–2019` consumer-card stock (`CNS = 82.541%`, `Equal_Base = 9.188%`), where remaining short-term bullet loans are heavily skewed toward legacy unpaid defaults (snapshot survivorship bias). In contrast, `97.696%` of OOS loans were originated in `2019–2020`, led by newly disbursed short-term bullet lending (`MTG = 45.904%`, `NH02 = 68.660%`, `Equal_Base = 67.460%`). Scoring OOS directly without vintage recalibration therefore flags `77.144%` of OOS loans as Groups 3–5—a clear signal that governance gates must sit ahead of automated provisioning.

![OOS PSI Drift](figures/fig10_oos_data_drift_psi.png)

---

## 3. Recommended Actions for Bank Risk Management

| Priority | Finding | Action | Owner |
|---|---|---|---|
| **P1 (Immediate)** | Severe OOS drift (`10/11` features `PSI >= 0.250`) and survivorship bias on bullet loans | Do not use raw OOS predictions for automated provisioning; run a shadow-mode pilot and recalibrate on origination cohorts that include paid-off loans. | Model Risk Management (MRM) |
| **P1 (Immediate)** | 5 silent OOS schema and FX defects | Deploy an automated Pre-Scoring Data Contract (VND FX check via `DUNO_QD`, canonical `SEX`, `Int64` branch IDs) and an alert gate whenever `PSI >= 0.250`. | Data Engineering & Credit IT |
| **P2 (Near-Term)** | Strong separation on Groups 1 & 5 vs. weak separation on Groups 2–4 | Use Tuned XGBoost for 3-tier triage: auto-clear high-confidence Group 1, auto-escalate high-confidence Group 5 to Collections, and route Groups 2–4 to credit officers. | Underwriting & Collections |
| **P2 (Medium-Term)** | Opposite risk behavior in short-term `CNS` vs. `MTG`/`CML` loans | Replace the single monolithic scorecard with product-segmented models (revolving cards vs. short-term agricultural/commercial bullet facilities). | Retail & SME Risk Modeling |
| **P3 (Strategic)** | Static terms miss DPD progression and external CIC downgrades (`456` loans) | Enrich the credit feature store with 6-month Days Past Due trends, payment-to-minimum ratios, collateral LTV, and CIC cross-bank delinquency counts. | CRO & Enterprise Data Office |

---

## 4. Repository Structure

```text
Credit-Risk-Assessment-Portfolio-Debt-Group-Classification-Traditional-vs.-Machine-Learning-Models/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── data/
│   ├── README.md
│   ├── Data_credit_rating_VN.xlsx
│   └── Out_of_sample_data126.csv
├── notebooks/
│   └── credit_risk_assessment_pipeline.ipynb
├── reports/
│   ├── Credit_Risk_Assessment_Report.pdf
│   └── Credit_Risk_Assessment_Report.docx
├── figures/
│   ├── fig01_target_and_migration.png
│   ├── fig02_hypothesis_eda.png
│   ├── fig03_skewness_log_transform.png
│   ├── fig04_mutual_information.png
│   ├── fig05_cv_leakage_and_tuning.png
│   ├── fig06_model_comparison_both_targets.png
│   ├── fig07_confusion_matrices.png
│   ├── fig08_shap_nhomno.png
│   ├── fig09_shap_nhomnomoi.png
│   └── fig10_oos_data_drift_psi.png
└── outputs/
    └── OOS_Predictions.csv
```

---

## 5. Quick Start

```bash
git clone https://github.com/HKT3125/Credit-Risk-Assessment-Portfolio-Debt-Group-Classification-Traditional-vs.-Machine-Learning-Models.git
cd Credit-Risk-Assessment-Portfolio-Debt-Group-Classification-Traditional-vs.-Machine-Learning-Models
pip install -r requirements.txt
jupyter notebook notebooks/credit_risk_assessment_pipeline.ipynb
```

All paths inside the notebook are relative to the `notebooks/` directory (`../data/`, `../figures/`, `../outputs/`), and the notebook runs top-to-bottom without manual edits.
