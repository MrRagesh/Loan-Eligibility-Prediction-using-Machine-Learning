# Loan Eligibility Prediction Website

A Flask web app that loads `loan_eligibility_ml.pkl` (RandomForestClassifier, 24 inputs)
and tells you whether an applicant is likely to be eligible for a loan.

## Run it

```bash
# 1. (recommended) create a virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# 2. install the exact versions
pip install -r requirements.txt

# 3. start the site
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

> The model was trained with **scikit-learn 1.7.2**. Keep that version pinned
> (it is in requirements.txt), otherwise pickle loading can warn or misbehave.

## Project layout

```
loan_app/
├── app.py                    Flask server, validation, prediction API
├── loan_eligibility_ml.pkl   your trained model
├── requirements.txt
├── templates/index.html      the page
└── static/
    ├── style.css
    └── app.js                live loan snapshot, form handling, result display
```

## How it works

1. You enter 19 details. The server calculates the other 5 model inputs the same way
   your dataset did: `total_income`, `proposed_emi` (standard EMI formula),
   `debt_to_income`, `loan_to_income`, `loan_to_value`.
2. The 24 values are put in the exact column order stored in the model and passed to
   `predict_proba`. A probability of 0.5 or more means **Eligible**.
3. The site shows the probability, a meter, and plain-language checks on the factors
   the model uses most (credit score, debt-to-income, past defaults, and so on).

## API

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | the website |
| `/api/predict` | POST | JSON in, prediction out |
| `/api/health` | GET | confirms the model loaded |
| `/api/model-info` | GET | model details and top factors |

Example:

```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
 "age":36,"gender":1,"married":1,"dependents":1,"education":2,"self_employed":0,
 "employment_years":10,"area_type":2,"applicant_income":95000,"coapplicant_income":40000,
 "savings_balance":1500000,"property_value":6000000,"credit_score":790,"existing_emi":6000,
 "existing_loans":1,"past_defaults":0,"loan_amount":2500000,"loan_term_months":240,"interest_rate":8.0}'
```

## Important

The model was trained on a **synthetic** dataset, so this site is for learning and demos.
It must not be used to make real lending decisions.
