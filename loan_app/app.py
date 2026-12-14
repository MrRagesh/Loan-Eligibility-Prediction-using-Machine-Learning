"""
Loan Eligibility Prediction - Flask app
Loads loan_eligibility_ml.pkl (RandomForestClassifier, 24 numeric features)
and serves a web form + JSON API.
"""
import os
import pickle
import warnings

import pandas as pd
import sklearn
from flask import Flask, jsonify, render_template, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join(BASE_DIR, "loan_eligibility_ml.pkl"))
TRAINED_WITH_SKLEARN = "1.7.2"

# --------------------------------------------------------------------------
# Load model once at start-up
# --------------------------------------------------------------------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    with open(MODEL_PATH, "rb") as fh:
        model = pickle.load(fh)

FEATURES = [str(c) for c in model.feature_names_in_]  # exact order the model expects
if sklearn.__version__ != TRAINED_WITH_SKLEARN:
    print(f"[warning] model was trained with scikit-learn {TRAINED_WITH_SKLEARN}, "
          f"but {sklearn.__version__} is installed. Run: pip install scikit-learn=={TRAINED_WITH_SKLEARN}")

IMPORTANCES = sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])

# --------------------------------------------------------------------------
# Input rules.  hard = rejected outside; train = range the model learned from
# --------------------------------------------------------------------------
FIELDS = {
    "age":                dict(label="Age", kind=int,   hard=(18, 75),        train=(21, 65)),
    "gender":             dict(label="Gender", kind=int, choices=(0, 1)),
    "married":            dict(label="Marital status", kind=int, choices=(0, 1)),
    "dependents":         dict(label="Dependents", kind=int, hard=(0, 10),    train=(0, 5)),
    "education":          dict(label="Education", kind=int, choices=(0, 1, 2, 3)),
    "self_employed":      dict(label="Employment type", kind=int, choices=(0, 1)),
    "employment_years":   dict(label="Work experience", kind=float, hard=(0, 50), train=(0, 40)),
    "area_type":          dict(label="Area type", kind=int, choices=(0, 1, 2)),
    "applicant_income":   dict(label="Applicant monthly income", kind=float, hard=(1000, 5_000_000), train=(12_000, 600_000)),
    "coapplicant_income": dict(label="Co-applicant monthly income", kind=float, hard=(0, 5_000_000), train=(0, 400_000)),
    "savings_balance":    dict(label="Savings balance", kind=float, hard=(0, 1_000_000_000)),
    "property_value":     dict(label="Property value", kind=float, hard=(0, 5_000_000_000)),
    "credit_score":       dict(label="Credit score", kind=int, hard=(300, 900), train=(300, 900)),
    "existing_emi":       dict(label="Existing monthly EMI", kind=float, hard=(0, 5_000_000)),
    "existing_loans":     dict(label="Existing loans", kind=int, hard=(0, 20), train=(0, 6)),
    "past_defaults":      dict(label="Past default", kind=int, choices=(0, 1)),
    "loan_amount":        dict(label="Loan amount", kind=float, hard=(10_000, 500_000_000), train=(50_000, 15_000_000)),
    "loan_term_months":   dict(label="Loan term", kind=int, choices=(12, 24, 36, 60, 84, 120, 180, 240, 300, 360)),
    "interest_rate":      dict(label="Interest rate", kind=float, hard=(1, 40), train=(6.5, 18)),
}


def parse_and_validate(payload):
    """Return (clean_values, errors)."""
    clean, errors = {}, {}
    for name, spec in FIELDS.items():
        raw = payload.get(name)
        if raw is None or str(raw).strip() == "":
            errors[name] = "This field is required."
            continue
        try:
            val = spec["kind"](float(raw))
        except (TypeError, ValueError):
            errors[name] = f"{spec['label']} must be a number."
            continue
        if "choices" in spec and val not in spec["choices"]:
            errors[name] = f"Choose a valid option for {spec['label'].lower()}."
        elif "hard" in spec and not (spec["hard"][0] <= val <= spec["hard"][1]):
            lo, hi = spec["hard"]
            errors[name] = f"{spec['label']} must be between {lo:,} and {hi:,}."
        else:
            clean[name] = val
    return clean, errors


def monthly_emi(principal, annual_rate_pct, months):
    r = annual_rate_pct / 1200.0
    if r == 0:
        return principal / months
    f = (1 + r) ** months
    return principal * r * f / (f - 1)


def build_features(v):
    """Derive the 5 computed columns exactly the way the training data did."""
    total_income = v["applicant_income"] + v["coapplicant_income"]
    proposed_emi = round(monthly_emi(v["loan_amount"], v["interest_rate"], v["loan_term_months"]))
    row = dict(v)
    row["total_income"] = total_income
    row["proposed_emi"] = proposed_emi
    row["debt_to_income"] = round((v["existing_emi"] + proposed_emi) / total_income, 4)
    row["loan_to_income"] = round(v["loan_amount"] / (total_income * 12), 4)
    row["loan_to_value"] = round(min(max(v["loan_amount"] / max(v["property_value"], 1), 0), 5), 4)
    return row


def signals(v, f):
    """Plain-language checks on the numbers the model leans on most."""
    out = []
    cs = v["credit_score"]
    out.append(dict(name="Credit score", value=str(cs),
                    status="good" if cs >= 720 else "watch" if cs >= 650 else "risk",
                    note="Strong" if cs >= 720 else "Fair" if cs >= 650 else "Low for most lenders"))
    d = f["debt_to_income"]
    out.append(dict(name="Debt-to-income", value=f"{d*100:.0f}%",
                    status="good" if d <= 0.40 else "watch" if d <= 0.55 else "risk",
                    note="Comfortable" if d <= 0.40 else "Stretched" if d <= 0.55 else "Too much of income goes to EMIs"))
    out.append(dict(name="Past defaults", value="Yes" if v["past_defaults"] else "None",
                    status="risk" if v["past_defaults"] else "good",
                    note="A previous default weighs heavily" if v["past_defaults"] else "Clean repayment record"))
    ltv = f["loan_to_value"]
    out.append(dict(name="Loan-to-property value", value=f"{ltv*100:.0f}%",
                    status="good" if ltv <= 0.8 else "watch" if ltv <= 1.2 else "risk",
                    note="Well covered" if ltv <= 0.8 else "Partly covered" if ltv <= 1.2 else "Loan exceeds property value"))
    lti = f["loan_to_income"]
    out.append(dict(name="Loan vs yearly income", value=f"{lti:.1f}x",
                    status="good" if lti <= 3 else "watch" if lti <= 6 else "risk",
                    note="Moderate" if lti <= 3 else "High" if lti <= 6 else "Very high"))
    return out


def range_notes(v):
    notes = []
    for name, spec in FIELDS.items():
        if "train" in spec and name in v:
            lo, hi = spec["train"]
            if not (lo <= v[name] <= hi):
                notes.append(f"{spec['label']} is outside the range the model was trained on "
                             f"({lo:,} to {hi:,}), so this prediction may be less reliable.")
    return notes


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
app = Flask(__name__)


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", model=type(model).__name__, features=len(FEATURES),
                   sklearn=sklearn.__version__)


@app.get("/api/model-info")
def model_info():
    return jsonify(
        algorithm="Random forest classifier",
        trees=len(model.estimators_),
        max_depth=model.max_depth,
        inputs=len(FEATURES),
        top_factors=[dict(feature=n, importance=round(float(i), 4)) for n, i in IMPORTANCES[:6]],
    )


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True) or {}
    values, errors = parse_and_validate(payload)
    if errors:
        return jsonify(ok=False, errors=errors), 400
    if values["applicant_income"] + values["coapplicant_income"] <= 0:
        return jsonify(ok=False, errors={"applicant_income": "Total income must be above zero."}), 400

    feats = build_features(values)
    X = pd.DataFrame([[feats[c] for c in FEATURES]], columns=FEATURES)
    proba = float(model.predict_proba(X)[0][list(model.classes_).index(1)])
    eligible = proba >= 0.5

    margin = abs(proba - 0.5) * 2
    confidence = "strong" if margin >= 0.6 else "moderate" if margin >= 0.3 else "borderline"

    return jsonify(
        ok=True,
        eligible=bool(eligible),
        probability=round(proba, 4),
        confidence=confidence,
        computed=dict(total_income=feats["total_income"], proposed_emi=feats["proposed_emi"],
                      debt_to_income=feats["debt_to_income"], loan_to_income=feats["loan_to_income"],
                      loan_to_value=feats["loan_to_value"]),
        signals=signals(values, feats),
        notes=range_notes(values),
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
