# Customer Churn Prediction

Predicts which telecom customers are likely to leave, so they can be contacted first.

**Live app:** https://kunal-churn-prediction.streamlit.app

## Data
[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn): 7,043 customers, 21 columns. 26.5% churned. 11 blank `TotalCharges` values (customers with 0 months) were set to 0.

## Key findings
| Group | Churn rate |
|---|---|
| Month-to-month / one-year / two-year contract | about 43% / 11% / 3% |
| Fiber optic / DSL / no internet | about 42% / 19% / 7% |
| Electronic check / other payment methods | about 45% / 15–19% |

These are associations and do not prove what causes churn.

## Model
Logistic regression with balanced class weights. 80% of customers were used for training and 20% (1,409) for testing.

| Metric (test set) | Score |
|---|---|
| Accuracy | 74% |
| Recall (churners) | 78% |
| Precision (churners) | 50% |

## Model comparison
5-fold cross-validation on the training data, without class weights, at a 0.3 cutoff:

| Model | Accuracy | Precision | Recall |
|---|---|---|---|
| Logistic regression | 76% | 54% | 76% |
| Random forest | 76% | 54% | 77% |
| Gradient boosting | 77% | 55% | 75% |

The three performed similarly, so the simpler logistic regression was kept.

## Risk scores (test set)
| Risk level (score) | Customers | Actually churned |
|---|---|---|
| Low (0–30) | 601 | 4.5% |
| Medium (30–50) | 227 | 23.8% |
| High (50–70) | 208 | 32.7% |
| Very high (70–100) | 373 | 60.3% |

The "Very high" group is 26% of test customers but includes about 60% of those who churned.

## Limitations
- About half of the customers flagged as likely to churn actually stayed.
- The score ranks risk and is not an exact probability.
- The data has no complaints, support calls or usage trends.

## Project files
- `01_EDA.ipynb`: data exploration and charts
- `train.py`: trains, tests and saves the model
- `evaluate.py`: compares three models
- `score_report.py`: analyses risk scores
- `app.py`: Streamlit web app

## Run locally (Windows, Python 3.13)
Download the dataset and put the CSV in a folder named `data`. Then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe -m streamlit run app.py
```
