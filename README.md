# Customer Churn Prediction

**Live app:** https://kunal-churn-prediction.streamlit.app

Predicts which telecom customers are likely to leave, using the Telco Customer Churn dataset (7,043 customers).

## Key findings
- 26.5% of customers churned.
- Churn by contract: about 43% month-to-month, 11% one-year, 3% two-year.
- Fiber optic customers churned more (about 42%) than DSL customers (19%).
- Electronic check users had the highest churn by payment method (about 45%).

## Model
Logistic regression with balanced class weights, tested on 1,409 customers not used in training.

| Metric | Score |
|---|---|
| Accuracy | 74% |
| Recall (churners) | 78% |
| Precision (churners) | 50% |

## Project files
- `01_EDA.ipynb`: data exploration and charts
- `train.py`: trains and saves the model
- `app.py`: Streamlit web app

## How to run (Windows)
Download the dataset from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and put the CSV in the `data` folder. Then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```
## Churn score analysis
| Risk level (score) | Customers | Actually churned |
|---|---|---|
| Low (0-30) | 601 | 4.5% |
| Medium (30-50) | 227 | 23.8% |
| High (50-70) | 208 | 32.7% |
| Very high (70-100) | 373 | 60.3% |

The score ranks risk and is not an exact probability.

## Other scripts
- `evaluate.py`: compares three models at three cutoffs
- `score_report.py`: churn scores by risk level and contract