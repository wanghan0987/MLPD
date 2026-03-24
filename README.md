# Freddie Mac MLPD Credit Risk Modeling (PD & LGD)

An explainable machine learning pipeline for building regulatory-grade credit risk models — Probability of Default (PD) and Loss Given Default (LGD) — using the Freddie Mac [Multifamily Loan Performance Database (MLPD)](https://mf.freddiemac.com/investors/data).

---

## Overview

This project develops credit risk models for Freddie Mac's multifamily loan portfolio using a two-stage approach:

1. **Explainable ML for feature selection** — LASSO, Random Forest, and gradient boosting (XGBoost/LightGBM) with SHAP-based attribution identify the most predictive and economically interpretable features.
2. **Regulatory-grade econometric models** — The selected features feed into logistic regression (PD) and OLS/Tobit regression (LGD), satisfying interpretability and auditability requirements for model risk management (e.g., SR 11-7).

The workflow is designed so that ML methods inform—but do not replace—econometric models, striking the balance between predictive power and regulatory acceptability.

---

## Data

**Source:** Freddie Mac Multifamily Loan Performance Database (MLPD), as of 2025Q2.

| File | Description | Size |
|---|---|---|
| `MLPD_datamart\mlpdy25q2_txt.txt` | Full panel database (bar-delimited), 1994–2025Q2 | ~211 MB |
| `MLPD_datamart\mlpd_y1994q1_y2008q4.csv.xlsx` | Snapshot data, 1994–2008 | ~19 MB |
| `MLPD_datamart\mlpd_y2009q1_y2025q2.csv.xlsx` | Snapshot data, 2009–2025Q2 | ~124 MB |
| `MLPD_data_dictionary.pdf` | Freddie Mac data dictionary | ~0.2 MB |
| `MLPD_Loss_Summary.pdf` | Freddie Mac loss summary | ~0.8 MB |
| `mlpd_terms_conditions.pdf` | Freddie Mac terms and conditions | ~0.07 MB |

The panel file contains one observation per loan per quarter (~61,000+ unique loans). The snapshot files contain one observation per loan at its last reported quarter.

**Data is not tracked in this repository.** Store raw and processed data outside the repo under:
- `C:\Users\Han Wang\projects\data\MLPD\raw`
- `C:\Users\Han Wang\projects\data\MLPD\processed`

See [Data Setup](#data-setup).

### Key Variables

| Field | Name | Description |
|---|---|---|
| `lnno` | Loan ID | Unique loan identifier |
| `quarter` | Quarter | Observation period (e.g., `y2020q1`) |
| `mrtg_status` | Loan Status | 100=Current, 200=60+DPD, 250=Mod w/ loss, 300=Foreclosure, 450=REO, 500=Closed |
| `amt_upb_endg` | Ending Balance | UPB at end of quarter |
| `amt_upb_pch` | Original Balance | UPB at Freddie Mac purchase |
| `rate_dcr` | Original DCR | Debt Service Coverage Ratio at origination |
| `rate_ltv` | Original LTV | Loan-to-Value ratio at origination |
| `rate_int` | Note Rate | Current interest rate |
| `code_int` | Rate Type | FIX or VAR |
| `cnt_mrtg_term` | Mortgage Term | Loan term in months |
| `cnt_io_per` | IO Period | Interest-only period in months |
| `code_st` | State | Property state |
| `geographical_region` | Metro | Geographic region |
| `Credit_loss` | Credit Loss | Realized credit loss (defaulted loans only) |
| `Sales_Price` | Sales Price | REO disposition price |

---

## Methodology

### Target Variables

**PD (Probability of Default)**
- Binary indicator: loan enters `mrtg_status ∈ {200, 250, 300, 450}` (60+ days delinquent or worse) at any point during its life.
- Modeled at the loan-level using origination and early-life characteristics, avoiding look-ahead bias.

**LGD (Loss Given Default)**
- Severity: `Credit_loss / amt_upb_pch` for disposed defaulted properties.
- From the loss summary: 172 disposed properties, total credit loss $376.9M, average severity ~32% (34.4% post-2008, 11.3% pre-2008).

### Pipeline

```
Raw Panel Data
    │
    ▼
1. Data Processing & EDA
   ├── Parse bar-delimited panel file
   ├── Construct loan-level features from origination snapshot
   ├── Label defaults and compute LGD for disposed properties
   └── Train/validation/test split (temporal: pre-2020 / 2020-2022 / 2023+)
    │
    ▼
2. Feature Engineering
   ├── Origination characteristics (LTV, DCR, rate, term, IO period)
   ├── Property characteristics (state, metro, unit count)
   ├── Loan structure (fixed vs. variable, balloon term, amortization)
   ├── Interaction terms and transformations
   └── Macro/vintage controls (origination year, rate environment)
    │
    ▼
3. Explainable ML — Feature Selection
   ├── LASSO Logistic Regression (L1 regularization path)
   ├── Random Forest (Gini impurity importance + permutation importance)
   ├── XGBoost / LightGBM (gain importance + SHAP values)
   └── Consensus feature ranking across methods
    │
    ▼
4. Econometric Models (Regulatory Use)
   ├── PD: Logistic Regression on SHAP-selected features
   │   ├── Coefficient sign/magnitude validation
   │   ├── Out-of-time validation (AUC, KS statistic, Gini coefficient)
   │   └── Calibration (Hosmer-Lemeshow test, reliability diagrams)
   └── LGD: OLS / Tobit / Beta Regression on SHAP-selected features
       ├── Fractional response model (LGD ∈ [0,1])
       ├── Out-of-time validation (RMSE, MAE)
       └── Residual analysis and heteroskedasticity checks
    │
    ▼
5. Model Validation & Reporting
   ├── SHAP summary plots (beeswarm, bar, dependence)
   ├── Partial dependence plots (PDPs)
   ├── Segment analysis (by vintage, LTV bucket, state, rate type)
   └── Regulatory documentation
```

### Explainability Strategy

The key modeling constraint is **regulatory interpretability**. ML models are used as **feature selectors and economic validators**, not as the final scoring model:

| ML Method | Role | Regulatory Benefit |
|---|---|---|
| LASSO | Automatic variable selection via L1 penalty; produces sparse, interpretable coefficient paths | Directly maps to logistic regression with fewer features |
| Random Forest | Non-parametric importance ranking; captures non-linearities | Validates LASSO selection; identifies interaction effects |
| XGBoost | Gradient boosting with SHAP decomposition | SHAP values provide additive feature attribution (local + global) |
| SHAP | Unified feature attribution across all models | Provides directional consistency checks against economic theory |

The final econometric models must satisfy:
- **Monotonicity**: Higher LTV → higher PD; lower DCR → higher PD
- **Economic interpretability**: All retained variables have theoretically grounded signs
- **Stability**: Coefficients stable across sub-samples and time periods

---

## Repository Structure

```
MLPD/
├── README.md
├── .gitignore
├── requirements.txt
│
├── notebooks/
│   ├── 01_EDA.ipynb             # Exploratory data analysis
│   ├── 02_feature_engineering.ipynb
│   ├── 03_PD_feature_selection.ipynb   # LASSO / RF / XGB + SHAP
│   ├── 04_PD_econometric.ipynb         # Logistic regression (final PD model)
│   ├── 05_LGD_feature_selection.ipynb
│   └── 06_LGD_econometric.ipynb        # OLS / Tobit (final LGD model)
│
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── loader.py            # Parse bar-delimited panel file
│   │   └── preprocess.py        # Feature construction, train/test split
│   ├── features/
│   │   └── engineer.py          # Feature engineering functions
│   ├── models/
│   │   ├── pd_model.py          # PD model classes (ML + econometric)
│   │   ├── lgd_model.py         # LGD model classes
│   │   └── selection.py         # SHAP-based feature selection utilities
│   └── utils/
│       ├── metrics.py           # AUC, KS, Gini, RMSE, calibration metrics
│       └── plots.py             # SHAP plots, PDPs, calibration curves
│
└── reports/
    ├── figures/                 # Model output charts
    └── model_documentation/     # Regulatory model documentation
```

---

## Data Setup

1. Download the MLPD from [https://mf.freddiemac.com/investors/data](https://mf.freddiemac.com/investors/data).
2. Place raw files and documentation under:

```text
C:\Users\Han Wang\projects\data\MLPD\raw\
├── MLPD_datamart\
│   ├── mlpdy25q2_txt.txt
│   ├── mlpd_y1994q1_y2008q4.csv.xlsx
│   └── mlpd_y2009q1_y2025q2.csv.xlsx
├── MLPD_data_dictionary.pdf
├── MLPD_Loss_Summary.pdf
└── mlpd_terms_conditions.pdf
```

3. Store derived outputs under:

```text
C:\Users\Han Wang\projects\data\MLPD\processed\
```

4. Keep code in the repository folder only:

```text
C:\Users\Han Wang\projects\repos\MLPD
```

5. If scripts expect direct file paths, point them to the nested datamart folder:

```text
C:\Users\Han Wang\projects\data\MLPD\raw\MLPD_datamart
```

6. Convert the raw files into easier-to-load parquet outputs with:

```bash
python scripts/convert_raw_to_parquet.py
```

This writes:

```text
C:\Users\Han Wang\projects\data\MLPD\processed\panel\mlpdy25q2_part_###.parquet
C:\Users\Han Wang\projects\data\MLPD\processed\panel\manifest.csv
C:\Users\Han Wang\projects\data\MLPD\processed\snapshots\*.parquet
```

---

## Setup

```bash
# Clone the repo
git clone https://github.com/hanisworking0987/MLPD.git
cd MLPD

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## Requirements

Core dependencies (see `requirements.txt`):

| Package | Purpose |
|---|---|
| `pandas`, `numpy` | Data manipulation |
| `scikit-learn` | LASSO, Random Forest, cross-validation, metrics |
| `xgboost`, `lightgbm` | Gradient boosting models |
| `shap` | SHAP-based feature attribution |
| `statsmodels` | Logistic regression, OLS, Tobit, diagnostic tests |
| `matplotlib`, `seaborn` | Visualization |
| `jupyter` | Notebooks |

---

## Portfolio Summary (as of 2025Q2)

From the MLPD Loss Summary:

| Metric | Value |
|---|---|
| Total unique loans (database) | ~61,200 |
| Loans defaulted with credit loss | 178 |
| Total defaulted UPB | $1,160 M |
| Total credit loss | $376.9 M |
| Average loss severity | ~32% |
| Post-2008 severity | 34.4% |
| Pre-2008 severity | 11.3% |

Notable risk concentrations in defaulted loans: GA (13%), TX (11%), FL (10%); high LTV buckets (75–82%) account for 45% of defaulted UPB; 7–10 year terms are disproportionately represented.

---

## License & Disclaimer

The MLPD data is provided by Freddie Mac for informational purposes only. This project is for **research and educational use**. Model outputs should not be used for investment decisions. See `mlpd_terms_conditions.pdf` for Freddie Mac's terms of use.

---

## References

- Freddie Mac Multifamily Loan Performance Database: https://mf.freddiemac.com/investors/data
- SR 11-7: Guidance on Model Risk Management (Federal Reserve / OCC)
- Lundberg, S. & Lee, S. (2017). A Unified Approach to Interpreting Model Predictions. *NeurIPS*.
- Tibshirani, R. (1996). Regression Shrinkage and Selection via the Lasso. *JRSS-B*.
