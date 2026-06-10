# Credit Default Scoring System

An IFRS 9-compliant Probability of Default (PD) scoring system for retail lending, developed under OSFI E-23 model governance guidelines.

## Business Context

This project predicts 12-month loan default probability across 307,511 retail applications, supporting IFRS 9 Stage 1/2/3 classification and credit loss reduction. The model design prioritizes regulatory interpretability (Logistic Regression scorecard) alongside a challenger XGBoost model, with full model validation reporting.

## Project Structure

```
credit-default-scoring/
├── notebooks/
│   ├── 01_eda.ipynb                  # Exploratory data analysis
│   ├── 02_woe_iv_features.ipynb      # WOE/IV feature engineering
│   ├── 03_modeling.ipynb             # Scorecard + XGBoost modeling
│   └── 04_model_validation.ipynb     # KS, Gini, PSI validation
├── src/
│   ├── features.py                   # WOE/IV feature pipeline
│   ├── modeling.py                   # Model training utilities
│   └── validation.py                 # Model validation metrics
├── requirements.txt
└── README.md
```

## Tech Stack

- **Feature Engineering:** OptBinning (WOE/IV), Scikit-Learn
- **Modeling:** Logistic Regression (champion), XGBoost (challenger)
- **Explainability:** SHAP
- **Validation:** KS Statistic, Gini Coefficient, PSI Monitoring
- **Data:** Home Credit Default Risk ([Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk))

## Regulatory Alignment

| Framework | Implementation |
|-----------|----------------|
| IFRS 9 | 12-month PD output with Stage 1/2/3 classification |
| OSFI E-23 | Champion-challenger model governance, model validation suite |
| Data Quality | PSI drift monitoring, null rate thresholds |

## Results

| Metric | Logistic Regression | XGBoost |
|--------|-------------------|---------|
| AUC-ROC | TBD | TBD |
| KS Statistic | TBD | TBD |
| Gini Coefficient | TBD | TBD |

*Results will be updated upon full pipeline completion.*

## Setup

```bash
# Clone the repo
git clone https://github.com/yunzhaol/credit-default-scoring.git
cd credit-default-scoring

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

## Data

Download the dataset from [Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data) and place all CSV files in `data/raw/`.

> Data files are excluded from this repository via `.gitignore` due to size constraints.

## Notebooks

Run notebooks in order:
1. `01_eda.ipynb` — Data exploration and feature type classification
2. `02_woe_iv_features.ipynb` — WOE/IV binning and IV-based feature selection
3. `03_modeling.ipynb` — Scorecard training and XGBoost challenger
4. `04_model_validation.ipynb` — KS, Gini, PSI model validation report

## Author

Yunzhao Li | [LinkedIn](https://linkedin.com/in/yunzhao-li23) | [GitHub](https://github.com/yunzhaol)
