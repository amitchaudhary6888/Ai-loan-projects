import os, tempfile
os.environ["LOANAI_DB"] = os.path.join(tempfile.mkdtemp(), "t.db")
from fastapi.testclient import TestClient
from app import app

c = TestClient(app)
APP = dict(annual_income=900000, loan_amount=500000, loan_term_months=60, cibil_score=760, monthly_emi=5000, employment_years=6,
           credit_utilization=.2, num_existing_loans=1, previous_defaults=0, home_ownership="Own", employment_type="Salaried", loan_purpose="Personal")
PW = "Passw0rd!x"


def signup(email):
    assert c.post("/api/register", json=dict(name="Test User", email=email, phone="9876543210", password=PW)).status_code == 201
    return {"Authorization": "Bearer " + c.post("/api/login", json=dict(email=email, password=PW)).json()["token"]}


def test_auth_and_isolation():
    a, b = signup("a@x.com"), signup("b@x.com")
    assert c.post("/api/register", json=dict(name="Dup", email="a@x.com", phone="9876543210", password=PW)).status_code == 409
    assert c.post("/api/login", json=dict(email="a@x.com", password="wrong-pass")).status_code == 401
    assert c.get("/api/dashboard").status_code == 401
    r = c.post("/api/applications", json=APP, headers=a)
    assert r.status_code == 201
    ref = r.json()["ref"]
    d = c.get(f"/api/applications/{ref}", headers=a).json()
    assert d["label"] in (0, 1) and d["factors"]
    assert c.get(f"/api/applications/{ref}", headers=b).status_code == 404  # another user's record
    assert c.post("/api/applications", json={**APP, "cibil_score": 1000}, headers=a).status_code == 422
    assert c.get("/api/dashboard", headers=a).json()["total"] == 1
    assert c.get("/api/dashboard", headers=b).json()["total"] == 0
    assert len(c.get(f"/api/applications?q={ref[3:11]}", headers=a).json()) == 1


def test_prediction_responds_to_inputs():
    h = signup("c@x.com")
    weak = {**APP, "cibil_score": 400, "previous_defaults": 3, "credit_utilization": .95, "loan_amount": 4000000}
    s, w = (c.get(f"/api/applications/{c.post('/api/applications', json=x, headers=h).json()['ref']}", headers=h).json() for x in (APP, weak))
    assert s["score"] > w["score"] and s["label"] == 1 and w["label"] == 0
