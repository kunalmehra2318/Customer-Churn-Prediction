import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import cross_val_predict, train_test_split

df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
X = pd.get_dummies(df.drop(columns=["customerID", "Churn"]))
y = df["Churn"].eq("Yes").astype(int)

# Compare using training data only, so the test set stays unseen
X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

models = {
    "Logistic regression": LogisticRegression(max_iter=10000),
    "Random forest": RandomForestClassifier(min_samples_leaf=5, random_state=42),
    "Gradient boosting": GradientBoostingClassifier(random_state=42),
}

for name, model in models.items():
    scores = cross_val_predict(model, X_train, y_train, cv=5,
                               method="predict_proba")[:, 1]
    print("\n" + name)
    for cutoff in [0.3, 0.5, 0.7]:
        pred = scores >= cutoff
        print(f"  cutoff {cutoff}: "
              f"accuracy {accuracy_score(y_train, pred):.2f}, "
              f"precision {precision_score(y_train, pred):.2f}, "
              f"recall {recall_score(y_train, pred):.2f}")