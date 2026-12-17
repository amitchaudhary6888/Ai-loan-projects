"""Train, compare and save the approval model.   python train.py [--csv your_data.csv]
A custom CSV needs the RAW columns from common.py plus an `approved` column (1 = approved, 0 = not approved)."""
import argparse, json
from pathlib import Path

import joblib, numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from common import CAT, NUM, RAW, add_features

HERE = Path(__file__).parent
(HERE / "models").mkdir(exist_ok=True)
(HERE / "data").mkdir(exist_ok=True)


def synthetic(n=6000, seed=42):
    """Rule-generated demo data (no public dataset has these exact fields). Labels follow underwriting-style rules + noise."""
    r = np.random.default_rng(seed)
    inc = np.round(r.lognormal(13.6, .5, n), -3)
    d = pd.DataFrame({
        "annual_income": inc,
        "loan_amount": np.round(inc * r.uniform(.2, 3.5, n), -3),
        "loan_term_months": r.choice([12, 24, 36, 60, 84, 120, 180], n),
        "cibil_score": np.clip(r.normal(700, 80, n), 300, 900).round(),
        "monthly_emi": np.round(inc / 12 * r.uniform(0, .4, n), -2),
        "employment_years": np.round(np.clip(r.exponential(5, n), 0, 40), 1),
        "credit_utilization": np.round(np.clip(r.normal(.35, .2, n), 0, 1), 2),
        "num_existing_loans": np.clip(r.poisson(1.5, n), 0, 10),
        "previous_defaults": np.clip(r.poisson(.2, n), 0, 5),
        "home_ownership": r.choice(["Rent", "Own", "Mortgage"], n, p=[.45, .3, .25]),
        "employment_type": r.choice(["Salaried", "Self-employed"], n, p=[.7, .3])})
    dti = (d.monthly_emi + d.loan_amount / d.loan_term_months) / (d.annual_income / 12)
    z = ((d.cibil_score - 650) / 60 - 3 * (dti - .5) - 1.2 * d.previous_defaults - 1.5 * (d.credit_utilization - .4)
         + .08 * d.employment_years.clip(upper=10) + .3 * (d.home_ownership == "Own") + r.normal(0, .8, n))
    d["approved"] = (z > 0).astype(int)
    for c in ("employment_years", "credit_utilization"):  # realistic gaps for the imputers to handle
        d.loc[r.random(n) < .02, c] = np.nan
    return d


def metrics(y, p):
    tn, fp, fn, tp = confusion_matrix(y, p).ravel()
    return {"accuracy": round(accuracy_score(y, p), 3), "precision": round(precision_score(y, p), 3),
            "recall": round(recall_score(y, p), 3), "f1": round(f1_score(y, p), 3),
            "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv"); a = ap.parse_args()
    raw = pd.read_csv(a.csv) if a.csv else synthetic()
    if not a.csv:
        raw.to_csv(HERE / "data" / "synthetic_loans.csv", index=False)
    df = raw.drop_duplicates().dropna(subset=["approved"])
    X, y = df[RAW], df["approved"].astype(int)
    # 70 / 15 / 15 stratified split; every transformer is fitted inside the pipeline on training rows only
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=.30, stratify=y, random_state=42)
    Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=.50, stratify=ytmp, random_state=42)

    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM + ["loan_to_income"]),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT)])
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=42, n_jobs=-1)}

    res, fitted = {}, {}
    for name, clf in models.items():
        pipe = Pipeline([("fe", FunctionTransformer(add_features)), ("pre", clone(pre)), ("clf", clf)]).fit(Xtr, ytr)
        fitted[name] = pipe
        res[name] = {"val": metrics(yva, pipe.predict(Xva)), "test": metrics(yte, pipe.predict(Xte))}
        print(f"{name:20s} val F1={res[name]['val']['f1']}  test F1={res[name]['test']['f1']}")
    best = max(res, key=lambda n: res[n]["val"]["f1"])  # selection uses validation only; test is for reporting
    baseline = {c: float(Xtr[c].median()) if c in NUM else Xtr[c].mode()[0] for c in RAW}
    joblib.dump({"pipeline": fitted[best], "name": best, "baseline": baseline}, HERE / "models" / "model.joblib")
    info = {"source": a.csv or "synthetic (rule-generated, seed 42)", "rows": len(df), "duplicates_removed": len(raw) - len(df),
            "approval_rate": round(float(y.mean()), 3), "split": "70/15/15 stratified",
            "train_rows": len(Xtr), "val_rows": len(Xva), "test_rows": len(Xte)}
    (HERE / "models" / "metrics.json").write_text(json.dumps({"selected": best, "dataset": info, "models": res}, indent=2))
    print("Selected:", best, info)


if __name__ == "__main__":
    main()
