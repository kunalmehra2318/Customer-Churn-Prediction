import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].eq("Yes").astype(int)

# Same test customers as in train.py
_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

model = joblib.load("models/churn_model.joblib")
report = X_test.copy()
report["score"] = model.predict_proba(X_test)[:, 1] * 100
report["churned"] = y_test * 100
report["risk"] = pd.cut(report["score"], [0, 30, 50, 70, 100],
                        labels=["Low", "Medium", "High", "Very high"],
                        include_lowest=True)

for col in ["risk", "Contract"]:
    table = report.groupby(col, observed=True).agg(
        customers=("score", "size"),
        average_score=("score", "mean"),
        actual_churn_percent=("churned", "mean"))
    print(table.round(1), "\n")

report["score"].plot(kind="hist", bins=20, title="Churn risk scores")
plt.xlabel("Score")
plt.show()