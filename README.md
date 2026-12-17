# LoanAI – AI-Based Loan Approval Prediction System

FastAPI backend, SQLite database, scikit-learn model, single-page web UI.

## Run (Windows)
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd backend
python train.py        # trains LR / Decision Tree / Random Forest, saves models/model.joblib + metrics.json
pytest -q              # auth, per-user isolation, validation, prediction tests
uvicorn app:app --reload
```
Open http://127.0.0.1:8000. Retrain locally with `python train.py` so the saved model matches your scikit-learn version.
Set `LOANAI_DB` to change the database file.

## What is real and what is not
- Predictions come from the saved scikit-learn pipeline; nothing is hardcoded or random.
- The dataset is **synthetic** (rule-generated, seed 42, `backend/data/synthetic_loans.csv`). Metrics describe how well the models recover those rules, not real-world lending accuracy. Do not quote them as real performance.
- To use your own data: `python train.py --csv your.csv` (needs the columns in `backend/common.py` plus `approved` = 1/0). Check that the label really is an approval decision. LendingClub's Fully Paid / Charged Off is repayment status, not approval.
- Splits are 70/15/15 stratified; imputers, scaler and encoder are fitted on training rows only; the model is chosen by validation F1.
- Explanations use an occlusion method. The model score is not calibrated and is labelled that way.
- CIBIL, income and all other inputs are self-reported and unverified.

## Not included
Admin dashboard, multi-step form with draft saving, PDF download (browser print is provided), email, password reset, profile editing, SHAP, XGBoost.
