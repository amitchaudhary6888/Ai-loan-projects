"""Feature definitions shared by training and the API (the pickled pipeline imports add_features from here)."""
NUM = ["annual_income", "loan_amount", "loan_term_months", "cibil_score", "monthly_emi",
       "employment_years", "credit_utilization", "num_existing_loans", "previous_defaults"]
CAT = ["home_ownership", "employment_type"]
RAW = NUM + CAT  # the only fields the model sees; everything else is profile-only

LABELS = {"annual_income": "Annual income", "loan_amount": "Loan amount", "loan_term_months": "Loan term (months)",
          "cibil_score": "CIBIL score", "monthly_emi": "Existing monthly EMI", "employment_years": "Employment length (years)",
          "credit_utilization": "Credit utilisation", "num_existing_loans": "Existing loans",
          "previous_defaults": "Previous defaults", "home_ownership": "Home ownership", "employment_type": "Employment type"}


def add_features(df):
    df = df[RAW].copy()
    df["loan_to_income"] = df["loan_amount"] / df["annual_income"].clip(lower=1)
    return df
