from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent

# Load and clean
df = pd.read_csv(ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

# Inputs (X) and answer (y)
X = df.drop(columns=["customerID", "Churn"])
y = df["Churn"].eq("Yes").astype(int)

# Keep 20% of customers aside for testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Scale numbers and convert text to numbers
numeric = ["tenure", "MonthlyCharges", "TotalCharges"]
categorical = [col for col in X.columns if col not in numeric]
prepare = ColumnTransformer([
    ("num", StandardScaler(), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
])

# Train
model = Pipeline([
    ("prepare", prepare),
    ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
])
model.fit(X_train, y_train)

# Test
predictions = model.predict(X_test)
print(classification_report(y_test, predictions, target_names=["Stayed", "Churned"]))
print(confusion_matrix(y_test, predictions))

# Save
(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(model, ROOT / "models" / "churn_model.joblib")
print("Model saved!")