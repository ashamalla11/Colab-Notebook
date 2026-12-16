# Predicting UK business turnover with machine learning

Group project. We estimate a UK company's yearly turnover (£) from the figures it publishes at Companies House: total assets, equity, employees, age, sector, region and legal form. The tuned Random Forest explains 57% of the variation in turnover on companies it has never seen (test R² 0.570). A typical prediction is off by a factor of about 5.

## Data

Fliar Research (2026), *UK Company Financials 2019–2025: 2M Companies*, free sample release, published 20 October 2026, licence CC BY-NC 4.0.

- Kaggle: https://www.kaggle.com/datasets/harshitkz/uk-company-financials-2019-2025
- Mendeley Data: https://doi.org/10.17632/8c9sw2x4d6.1

`data/uk_company_financials_2019_2025_sample.csv` is the raw file (100,000 company-years). `data/UK_Companies_Cleaned_2023_2025.csv` is Member 1's cleaned output (2,261 company-years from 1,263 companies, fiscal 2023 to 2025).

## Notebooks

Run them in this order. Each one asks for its input files if they aren't in the session.

| Notebook | Owner | What it does | Needs | Produces | Time |
|---|---|---|---|---|---|
| `Member1_Cleaning_EDA.ipynb` | Member 1 | Cleaning, feature columns, EDA charts | raw CSV | cleaned CSV | about 1 min |
| `Member2_Models_CV_RFE_Tuning.ipynb` | Member 2 | Features, grouped split, pipeline, 5 models + baseline, 5-fold CV, RFE, GridSearchCV | cleaned CSV | `member2_split.csv`, `member2_best_params.json`, `member2_rfe_ranking.csv` | 5 to 10 min |
| `Member3_Testing_Evaluation_Leakage.ipynb` | Member 3 | Final test, plots, error audit, permutation importance, compact model, leakage check | cleaned CSV + Member 2's three files | test results and charts | about 1 min |

The `outputs/` folder holds the files and charts from our own run, so you can compare.

## How to run

**Google Colab (easiest):** open colab.research.google.com, choose File → Upload notebook, then Runtime → Run all. Upload the files it asks for.

**Local Jupyter:** install the packages, put each notebook's input files in the same folder as the notebook, and run all cells.

```
pip install -r requirements.txt
jupyter notebook
```

Everything uses `random_state = 42`, so results repeat exactly.

## Results (hold-out test set: 448 rows from 253 unseen companies)

| Model (tuned) | RMSE (log £) | MAE (log £) | R² |
|---|---|---|---|
| Random Forest | 2.25 | 1.62 | 0.570 |
| Ridge Regression | 2.30 | 1.61 | 0.550 |
| Linear Regression | 2.31 | 1.62 | 0.546 |
| Gradient Boosting | 2.33 | 1.64 | 0.538 |
| Support Vector Regression | 2.38 | 1.55 | 0.518 |
| Mean baseline | 3.43 | 2.60 | 0.000 |

Other findings:

- RFE: 15 of the 51 encoded inputs give the same test R² (0.570) as all of them.
- Errors are largest for large companies (typical error factor 15×) and smallest for micro and small firms (about 4×).
- Adding profit and accounts type would lift cross-validated R² from 0.577 to 0.632. Both are only available when turnover is already published, so we leave them out.
