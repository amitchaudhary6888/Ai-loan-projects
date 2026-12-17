"""LoanAI API: registration/login, validated applications, predictions from the saved model, per-user history."""
import hashlib, hmac, json, os, secrets, sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

import joblib, pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from common import LABELS, RAW, add_features  # noqa: F401  (add_features is needed to unpickle the pipeline)

HERE = Path(__file__).parent
DB = os.getenv("LOANAI_DB", str(HERE / "loanai.db"))
bundle = joblib.load(HERE / "models" / "model.joblib")  # run `python train.py` first
METRICS = json.loads((HERE / "models" / "metrics.json").read_text())
app = FastAPI(title="LoanAI")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; c.execute("PRAGMA foreign_keys=ON"); return c


with db() as c:
    c.executescript("""
    CREATE TABLE IF NOT EXISTS users(id INTEGER PRIMARY KEY, name TEXT, email TEXT UNIQUE, phone TEXT, pw TEXT, created TEXT);
    CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY, user_id INTEGER REFERENCES users(id), expires TEXT);
    CREATE TABLE IF NOT EXISTS applications(ref TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id), created TEXT,
        loan_amount REAL, cibil INTEGER, label INTEGER, score REAL, inputs TEXT, factors TEXT);""")


def hash_pw(pw, salt=None):
    salt = salt or secrets.token_bytes(16)
    return salt.hex() + "$" + hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1).hex()


def check_pw(pw, stored):
    return hmac.compare_digest(hash_pw(pw, bytes.fromhex(stored.split("$")[0])), stored)


class Reg(BaseModel):
    name: str = Field(min_length=2, max_length=80)
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=120)
    phone: str = Field(pattern=r"^\d{10}$")
    password: str = Field(min_length=8, max_length=128)


class Login(BaseModel):
    email: str
    password: str


class Application(BaseModel):
    annual_income: float = Field(gt=0, le=1e9)
    loan_amount: float = Field(gt=0, le=1e9)
    loan_term_months: int = Field(ge=6, le=360)
    cibil_score: int = Field(ge=300, le=900)
    monthly_emi: float = Field(ge=0, le=1e7)
    employment_years: float = Field(ge=0, le=60)
    credit_utilization: float = Field(ge=0, le=1)
    num_existing_loans: int = Field(ge=0, le=30)
    previous_defaults: int = Field(ge=0, le=20)
    home_ownership: Literal["Rent", "Own", "Mortgage"]
    employment_type: Literal["Salaried", "Self-employed"]
    loan_purpose: Literal["Personal", "Home", "Education", "Business", "Vehicle"] = "Personal"  # profile-only


def user(authorization: str = Header(None)):
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "Please sign in")
    h = hashlib.sha256(authorization[7:].encode()).hexdigest()
    with db() as c:
        u = c.execute("SELECT u.* FROM sessions s JOIN users u ON u.id=s.user_id WHERE s.token=? AND s.expires>?", (h, now())).fetchone()
    if not u:
        raise HTTPException(401, "Session expired, please sign in again")
    return u


@app.post("/api/register", status_code=201)
def register(b: Reg):
    try:
        with db() as c:
            c.execute("INSERT INTO users(name,email,phone,pw,created) VALUES(?,?,?,?,?)",
                      (b.name.strip(), b.email.lower(), b.phone, hash_pw(b.password), now()))
    except sqlite3.IntegrityError:
        raise HTTPException(409, "An account with this email already exists")
    return {"ok": True}


@app.post("/api/login")
def login(b: Login):
    with db() as c:
        u = c.execute("SELECT * FROM users WHERE email=?", (b.email.lower(),)).fetchone()
        if not u or not check_pw(b.password, u["pw"]):
            raise HTTPException(401, "Invalid email or password")
        tok = secrets.token_urlsafe(32)
        exp = (datetime.now(timezone.utc) + timedelta(days=7)).isoformat(timespec="seconds")
        c.execute("INSERT INTO sessions VALUES(?,?,?)", (hashlib.sha256(tok.encode()).hexdigest(), u["id"], exp))
    return {"token": tok}


@app.post("/api/logout")
def logout(authorization: str = Header(None), u=Depends(user)):
    with db() as c:
        c.execute("DELETE FROM sessions WHERE token=?", (hashlib.sha256(authorization[7:].encode()).hexdigest(),))
    return {"ok": True}


@app.get("/api/me")
def me(u=Depends(user)):
    return {"name": u["name"], "email": u["email"]}


def predict(d):
    """Prediction from the saved pipeline + occlusion explanation: swap each input for the typical training value
    and measure how much the model score moves."""
    pipe, base = bundle["pipeline"], bundle["baseline"]
    rows = pd.DataFrame([d] + [{**d, f: base[f]} for f in RAW])[RAW]
    p = pipe.predict_proba(rows)[:, 1]
    label = int(pipe.predict(rows.iloc[[0]])[0])
    factors = sorted(({"label": LABELS[f], "value": d[f], "effect": round(float(p[0] - p[i + 1]), 3)} for i, f in enumerate(RAW)),
                     key=lambda x: -abs(x["effect"]))[:6]
    return label, float(p[0]), factors


@app.post("/api/applications", status_code=201)
def create(a: Application, u=Depends(user)):
    d = a.model_dump(); purpose = d.pop("loan_purpose")
    label, score, factors = predict(d)
    ref = f"LA-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(3).upper()}"
    with db() as c:
        c.execute("INSERT INTO applications VALUES(?,?,?,?,?,?,?,?,?)",
                  (ref, u["id"], now(), a.loan_amount, a.cibil_score, label, score, json.dumps({**d, "loan_purpose": purpose}), json.dumps(factors)))
    return {"ref": ref}


def out(r):
    return {k: r[k] for k in ("ref", "created", "label", "score", "loan_amount", "cibil")}


@app.get("/api/applications")
def apps(q: str = "", u=Depends(user)):
    with db() as c:
        rows = c.execute("SELECT * FROM applications WHERE user_id=? AND ref LIKE ? ORDER BY created DESC", (u["id"], f"%{q.strip()}%")).fetchall()
    return [out(r) for r in rows]


@app.get("/api/applications/{ref}")
def one(ref: str, u=Depends(user)):
    with db() as c:
        r = c.execute("SELECT * FROM applications WHERE ref=? AND user_id=?", (ref, u["id"])).fetchone()
    if not r:
        raise HTTPException(404, "Application not found")
    return {**out(r), "inputs": json.loads(r["inputs"]), "factors": json.loads(r["factors"])}


@app.get("/api/dashboard")
def dashboard(u=Depends(user)):
    with db() as c:
        rows = c.execute("SELECT * FROM applications WHERE user_id=? ORDER BY created DESC", (u["id"],)).fetchall()
    ok = sum(r["label"] for r in rows)
    return {"total": len(rows), "approved": ok, "rejected": len(rows) - ok,
            "latest_cibil": rows[0]["cibil"] if rows else None, "recent": [out(r) for r in rows[:5]]}


@app.get("/api/model")
def model_info():
    return METRICS


@app.get("/")
def index():
    return FileResponse(HERE.parent / "frontend" / "index.html")
