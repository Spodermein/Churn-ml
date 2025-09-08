
### `src/train.py`
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import joblib

DATA_PATH = Path("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_PATH = Path("models/model.joblib")

def load_data():
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        # target: "Churn" with Yes/No -> 1/0
        df["Churn"] = df["Churn"].str.strip().str.lower().map({"yes": 1, "no": 0})
        y = df["Churn"].astype(int)
        X = df.drop(columns=["Churn", "customerID"], errors="ignore")
        if "TotalCharges" in X.columns:
            X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce").fillna(0)
        return X, y
    # Tiny synthetic fallback so script still runs if CSV missing
    import numpy as np
    rng = np.random.RandomState(42)
    n = 2000
    X = pd.DataFrame({
        "tenure": rng.randint(0, 72, size=n),
        "monthly_charges": rng.normal(70, 30, size=n).clip(5, 200),
        "contract": rng.choice(["month-to-month", "one-year", "two-year"], size=n, p=[0.6, 0.25, 0.15]),
        "internet_service": rng.choice(["dsl", "fiber", "none"], size=n, p=[0.4, 0.5, 0.1]),
        "paperless_billing": rng.choice(["yes","no"], size=n, p=[0.7,0.3]),
    })
    y = ((X["contract"] == "month-to-month") & (X["monthly_charges"] > 80)).astype(int)
    return X, y

def main():
    X, y = load_data()
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    pipe = Pipeline([
        ("pre", pre),
        ("clf", LogisticRegression(max_iter=1000))
        #("clf", RandomForestClassifier(n_estimators=300, max_depth=None, class_weight="balanced", random_state=42))
        #("clf", XGBClassifier(n_estimators=300,learning_rate=0.1,max_depth=6,subsample=0.8,colsample_bytree=0.8,eval_metric="logloss",random_state=42))
    ])

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pipe.fit(Xtr, ytr)
    ypred = pipe.predict(Xte)
    proba = None
    if hasattr(pipe.named_steps["clf"], "predict_proba"):
        proba = pipe.predict_proba(Xte)[:, 1]

    print("\n=== Evaluation ===")
    print(classification_report(yte, ypred, digits=4))
    if proba is not None:
        print("ROC-AUC:", roc_auc_score(yte, proba))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH.resolve()}")

if __name__ == "__main__":
    main()
