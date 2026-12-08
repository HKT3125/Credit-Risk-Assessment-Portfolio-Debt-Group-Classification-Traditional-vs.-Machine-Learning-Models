# Data Dictionary & Ingestion Notes

This directory holds the anonymized historical credit-rating dataset and the unlabelled out-of-sample (OOS) portfolio used in the analysis.

## Files

| File | Rows | Columns | Format | Role |
|---|---:|---:|---|---|
| `Data_credit_rating_VN.xlsx` | `27,001` | `21` | Excel (`saoke_td_ct`) | Labelled historical training and holdout dataset (`26,949` rows after removing `7` invalid dates and `45` exact duplicates) |
| `Out_of_sample_data126.csv` | `25,000` | `18` | Semicolon-delimited (`;`), comma decimals | Unlabelled out-of-sample scoring and drift-audit dataset |

## Column Descriptions

| Column | Type | Description | Preprocessing Handling |
|---|---|---|---|
| `MJACCTTYPCD` | Categorical | Major loan segment (`CNS`: Consumer, `MTG`: Agricultural/Mortgage, `CML`: Commercial) | One-Hot encoded; combined with `DESC_TIME` into `PROD_TERM` |
| `MJACCTTYPDESC` | Categorical | Text description of `MJACCTTYPCD` | Dropped (1-to-1 duplicate) |
| `CURRMIACCTTYPCD` | Categorical | Specific loan account / product code (e.g., `VS01`, `VS02`, `NH02`, `TH01`) | Rare categories (`< 50` in Train) grouped to `OTHER`, then One-Hot encoded |
| `MIACCTTYPDESC` | Categorical | Text description of `CURRMIACCTTYPCD` | Dropped (1-to-1 duplicate) |
| `LOAIKH` | Integer | Customer type (`1`: Individual, `2`: Corporate) | Converted to binary `IS_CORPORATE` |
| `SEX` | Categorical | Borrower title (`ONG`, `MR`, `BA`, `MRS`, `MS`, or missing) | Imputed as `KHONG_XD` and standardized (`NAM`, `NU`, `KHONG_XD`) |
| `BASE_BAL` | Numeric | Initial disbursed principal (native currency) | Converted to VND for OOS USD rows (`FX = 23,175.000`), then `log1p` transformed |
| `CURR_BAL` | Numeric | Current outstanding principal (native currency) | Replaced with `DUNO_QD` (VND equivalent) for OOS consistency, then `log1p` transformed |
| `DUNO_QD` | Numeric | Outstanding principal converted to VND (`100.000%` equal to `CURR_BAL` on VND rows) | Used for exact VND normalization on `16` OOS USD rows, then dropped |
| `CURRENCYCD` | Categorical | Currency code (`100.000%` `VND` in Train; `16` `USD` rows in OOS) | Used for FX normalization, then dropped |
| `OPEN_DATE` | Date | Loan opening / origination date | Combined with `NGAYDENHAN` into `LOG_LOAN_TERM`; raw year excluded to prevent extrapolation |
| `NGAYDENHAN` | Date | Scheduled loan maturity date | Combined with `OPEN_DATE` into `LOG_LOAN_TERM`; `106` OOS invalid terms flagged via `IS_INVALID_TERM` and median-imputed (`1,461.000` days) |
| `ID_TIME` | Integer | Numeric maturity bucket code (`1`, `2`, `3`) | Dropped (1-to-1 duplicate of `DESC_TIME`) |
| `DESC_TIME` | Categorical | Maturity bucket (`Vay ngan han`, `Vay trung han`, `Vay dai han`) | One-Hot encoded; combined with `MJACCTTYPCD` into `PROD_TERM` |
| `ORGNBR` | Categorical ID | Lending branch ID | Cast via `Int64` to string (`"12.0"` -> `"12"`), rare `< 100` grouped to `OTHER` |
| `PARENTORGNBR` | Categorical ID | Parent/regional branch ID | Cast via `Int64` to string (`"12.0"` -> `"12"`), One-Hot encoded |
| `LAISUAT` | Numeric | Contractual annual interest rate (`0.000` to `0.430`) | Comma decimals parsed on OOS; retained with `IS_ZERO_RATE` flag (`47.382%` zero-rate cards) |
| `MUCDICHVAY` | Categorical | Loan purpose code and label | Rare categories (`< 50` in Train) grouped to `OTHER`, then One-Hot encoded |
| `NHOMNO` | Target (`1–5`) | Internal facility debt group (Train only) | Primary multi-class prediction target |
| `NHOMNOMOI` | Target (`1–5`) | Reclassified regulatory strictest debt group after CIC rules (Train only) | Secondary multi-class prediction target |
| `NHOMNO_TCBS` | Reference | Post-origination delinquency status (`CURR`, `GRP2`–`GRP5`; Train only) | Excluded from features to prevent target leakage |
