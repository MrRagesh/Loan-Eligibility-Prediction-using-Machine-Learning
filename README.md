# 🏦 Loan Eligibility Prediction using Machine Learning

An end-to-end machine learning project that predicts whether a loan applicant would be **approved** or **rejected**, then deploys the trained model as a live, interactive **Flask web application**.

The model is a **Random Forest Classifier** trained on **100,000 synthetic loan applications** (24 features). The web app collects 19 applicant details, derives 5 financial ratios on the fly, and returns an approval probability along with a plain-language breakdown of the key risk signals.

> ⚠️ The dataset is **synthetic**. This project is for learning and demonstration — it must **not** be used to make real lending decisions.

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Tech Stack](#-tech-stack)
3. [Project Structure](#-project-structure)
4. [Dataset](#-dataset)
5. [Feature Engineering](#-feature-engineering)
6. [Model Building & Training](#-model-building--training)
7. [Model Performance](#-model-performance)
8. [Web Application](#-web-application)
9. [API Reference](#-api-reference)
10. [Installation & Running Locally](#-installation--running-locally)
11. [How the Prediction Works](#-how-the-prediction-works)
12. [Key Findings & Insights](#-key-findings--insights)
13. [Limitations & Disclaimer](#-limitations--disclaimer)

---

## 🎯 Project Overview

This project follows a complete ML workflow:

```
Data Collection → EDA → Feature Engineering → Model Training → Evaluation → Deployment
```

- **Notebook** (`Loan Eligibility Prediction using Machine Learning.ipynb`): data loading, exploration, multi-collinearity checks, model comparison (Logistic Regression, Decision Tree, AdaBoost, Random Forest) and final model serialization.
- **Flask App** (`loan_app/`): a responsive web UI that lets users fill in applicant details and see an instant eligibility verdict with supporting risk signals.

The goal is to demonstrate how a tabular classification model moves from a Jupyter notebook to a usable web service.

---

## 🛠 Tech Stack

| Layer | Tools |
|---|---|
| **Language** | Python 3.10 |
| **Data Analysis** | pandas, numpy |
| **Visualization** | matplotlib, seaborn |
| **Machine Learning** | scikit-learn 1.7.2 |
| **Model Algorithm** | RandomForestClassifier (criterion=`log_loss`, 100 trees, max depth 9) |
| **Web Framework** | Flask 3.x |
| **Frontend** | HTML5, CSS3 (custom design system), vanilla JavaScript |
| **Serialization** | pickle (`.pkl`) |

---

## 📁 Project Structure

```
Loan Eligibility Prediction ML/
├── Loan Eligibility Prediction using Machine Learning.ipynb   # EDA + model training notebook
├── loan_eligibility_dataset.csv                                # 100,000-row synthetic dataset
├── loan_eligibility_ml.pkl                                     # trained model (root copy)
├── .gitignore
├── README.md                                                   # this file
│
└── loan_app/                                                   # Flask web application
    ├── app.py                                                  # server, validation, prediction API
    ├── loan_eligibility_ml.pkl                                 # trained model (app copy)
    ├── requirements.txt
    ├── README.md                                               # app-specific docs
    ├── templates/
    │   └── index.html                                          # single-page UI
    └── static/
        ├── style.css                                           # custom design system
        └── app.js                                              # live snapshot, form handling, result rendering
```

---

## 📊 Dataset

**File:** `loan_eligibility_dataset.csv`

| Property | Value |
|---|---|
| Rows | 100,000 |
| Columns | 26 (`applicant_id` + 24 features + `loan_status`) |
| Missing values | 0 |
| Target | `loan_status` (0 = Rejected, 1 = Approved) |
| Class balance | 65% Approved (1) / 35% Rejected (0) |

### Columns

| Column | Type | Description |
|---|---|---|
| `applicant_id` | int | Unique row identifier (dropped before training) |
| `age` | int | Applicant age |
| `gender` | int | 0 = Female, 1 = Male |
| `married` | int | 0 = Single, 1 = Married |
| `dependents` | int | Number of dependents |
| `education` | int | 0 = Below 12th, 1 = Graduate, 2 = Postgraduate, 3 = Professional/PhD |
| `self_employed` | int | 0 = Salaried, 1 = Self-employed |
| `employment_years` | float | Years of work experience |
| `area_type` | int | 0 = Rural, 1 = Semi-urban, 2 = Urban |
| `applicant_income` | float | Monthly income of applicant (₹) |
| `coapplicant_income` | float | Monthly income of co-applicant (₹) |
| `total_income` | float | applicant + co-applicant income (computed) |
| `credit_score` | int | Credit score (300–900) |
| `existing_emi` | float | Existing monthly EMI (₹) |
| `existing_loans` | int | Number of active loans |
| `past_defaults` | int | 0 = No, 1 = Yes |
| `savings_balance` | float | Savings account balance (₹) |
| `property_value` | float | Value of owned property (₹) |
| `loan_amount` | float | Requested loan amount (₹) |
| `loan_term_months` | int | Loan tenure in months |
| `interest_rate` | float | Annual interest rate (%) |
| `proposed_emi` | float | EMI of the requested loan (computed) |
| `debt_to_income` | float | (existing EMI + proposed EMI) / total income |
| `loan_to_income` | float | loan_amount / (total_income × 12) |
| `loan_to_value` | float | loan_amount / property_value |
| `loan_status` | int | **Target** — 0 = Rejected, 1 = Approved |

---

## 🔧 Feature Engineering

The model uses **24 input features**. Of these, **19** are entered directly by the user and **5** are derived at prediction time (identically to how they were computed in the dataset):

| Derived Feature | Formula |
|---|---|
| `total_income` | `applicant_income + coapplicant_income` |
| `proposed_emi` | Standard amortization: `P·r·(1+r)^n / ((1+r)^n − 1)` where `r = rate/1200` |
| `debt_to_income` | `(existing_emi + proposed_emi) / total_income` |
| `loan_to_income` | `loan_amount / (total_income × 12)` |
| `loan_to_value` | `loan_amount / property_value` (clamped to 0–5) |

These ratios capture the classic "can they afford it?" signals lenders look at: repayment burden relative to income and the loan's security relative to the asset.

---

## 🤖 Model Building & Training

### Pipeline (from the notebook)

1. **Load data** → `pd.read_csv('loan_eligibility_dataset.csv')`
2. **EDA** → shape, `describe()`, null check, dtypes, correlation matrix.
3. **Split X/y** → drop `applicant_id` and `loan_status`; `y = loan_status`.
4. **Train/test split** → `train_test_split(X, y, train_size=0.70, shuffle=True, random_state=42)`.
5. **Candidate models** (experimented):
   - Logistic Regression
   - Decision Tree (`criterion="log_loss"`, `max_depth=9`)
   - AdaBoost
   - **Random Forest** ← selected final model
6. **Train** → `RandomForestClassifier(criterion="log_loss", n_estimators=100, max_depth=9)`
7. **Evaluate** → accuracy, classification report, confusion matrix, ROC curve.
8. **Serialize** → `pickle.dump(model, open("loan_eligibility_ml.pkl", "wb"))`.

### Final Model Configuration

| Hyperparameter | Value |
|---|---|
| Algorithm | `RandomForestClassifier` |
| Criterion | `log_loss` |
| `n_estimators` | 100 |
| `max_depth` | 9 |
| Train / Test split | 70 / 30 |

---

## 📈 Model Performance

The Random Forest classifier was evaluated on both the training and held-out test sets using accuracy, precision/recall/F1 (classification report), confusion matrix, and ROC curves. The model achieves strong separation between approved and rejected applications, driven primarily by credit score and debt-to-income ratio (see [Key Findings](#-key-findings--insights)).

> Refer to the notebook cells under **"8. Model Evaluation"** for the exact train/test accuracy scores, classification reports, confusion matrices, and ROC-AUC values.

---

## 🌐 Web Application

The Flask app (`loan_app/app.py`) serves a single-page interface at `http://127.0.0.1:5000`.

### UI Sections

- **Header** — title and short description.
- **Example presets** — one-click "Strong application", "Borderline", and "High risk" sample forms, plus "Clear form".
- **Form fields** (4 fieldsets):
  1. *About the applicant* — age, gender, marital status, dependents, education, employment type, work experience, area.
  2. *Income and assets* — applicant & co-applicant income, savings balance, property value.
  3. *Credit history* — credit score, existing EMI, active loans, past defaults.
  4. *The loan* — loan amount, term, interest rate.
- **Loan snapshot (live sidebar)** — combined income, new EMI, DTI, loan-to-income, loan-to-value — all update as the user types.
- **Result panel** — verdict (Eligible / Not eligible), probability meter with the 50% threshold, confidence label, and plain-language risk signals.
- **Footer** — auto-loaded model info card (algorithm, tree count, top factors).

### Design System (CSS custom properties)

The UI uses a teal/neutral palette with semantic status colors (`--good`, `--watch`, `--risk`), the **Bricolage Grotesque** (display) and **IBM Plex Sans** (body) fonts, and is fully responsive with breakpoints at 900px and 560px.

---

## 🔌 API Reference

The app exposes four routes:

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Renders the web page |
| `/api/health` | GET | Confirms the model loaded; returns model type, feature count, sklearn version |
| `/api/model-info` | GET | Returns algorithm, tree count, max depth, input count, and top 6 feature importances |
| `/api/predict` | POST | Accepts a JSON payload of applicant fields and returns a prediction |

### `POST /api/predict`

**Request body** (all 19 fields required):

```json
{
  "age": 36,
  "gender": 1,
  "married": 1,
  "dependents": 1,
  "education": 2,
  "self_employed": 0,
  "employment_years": 10,
  "area_type": 2,
  "applicant_income": 95000,
  "coapplicant_income": 40000,
  "savings_balance": 1500000,
  "property_value": 6000000,
  "credit_score": 790,
  "existing_emi": 6000,
  "existing_loans": 1,
  "past_defaults": 0,
  "loan_amount": 2500000,
  "loan_term_months": 240,
  "interest_rate": 8.0
}
```

**Response (success, `200`):**

```json
{
  "ok": true,
  "eligible": true,
  "probability": 0.87,
  "confidence": "strong",
  "computed": {
    "total_income": 135000,
    "proposed_emi": 20916,
    "debt_to_income": 0.1994,
    "loan_to_income": 1.5432,
    "loan_to_value": 0.4167
  },
  "signals": [ ... ],
  "notes": [ ... ]
}
```

**Response (validation error, `400`):**

```json
{
  "ok": false,
  "errors": { "credit_score": "Credit score must be between 300 and 900." }
}
```

### Example: call the API with curl

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age":36,"gender":1,"married":1,"dependents":1,"education":2,"self_employed":0,"employment_years":10,"area_type":2,"applicant_income":95000,"coapplicant_income":40000,"savings_balance":1500000,"property_value":6000000,"credit_score":790,"existing_emi":6000,"existing_loans":1,"past_defaults":0,"loan_amount":2500000,"loan_term_months":240,"interest_rate":8.0}'
```

---

## 🚀 Installation & Running Locally

### Prerequisites
- Python 3.10
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/MrRagesh/Loan-Eligibility-Prediction-using-Machine-Learning.git
cd Loan-Eligibility-Prediction-using-Machine-Learning

# 2. Create a virtual environment (recommended)
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r loan_app/requirements.txt

# 4. Run the app
cd loan_app
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

> ⚠️ **scikit-learn version pinning:** the model was serialized with **scikit-learn 1.7.2**. Using a different version may produce a warning or unpredictable behavior. The version is pinned in `loan_app/requirements.txt`.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PORT` | `5000` | Port the Flask server binds to |
| `MODEL_PATH` | `<app_dir>/loan_eligibility_ml.pkl` | Path to the model pickle file |

---

## 🧮 How the Prediction Works

1. The user submits the form → `app.js` POSTs the 19 fields as JSON to `/api/predict`.
2. `parse_and_validate()` checks each field against allowed choices or hard numeric ranges (e.g. credit score 300–900, interest rate 1–40%). Invalid input returns a `400` with field-level errors.
3. `build_features()` derives the 5 computed columns (`total_income`, `proposed_emi`, `debt_to_income`, `loan_to_income`, `loan_to_value`) **exactly as in the training data**.
4. The 24 values are arranged in the exact column order stored in `model.feature_names_in_` and passed to `model.predict_proba()`.
5. A probability **≥ 0.5** → **Eligible**. The margin from 0.5 maps to a confidence label:
   - `≥ 0.80` → **strong**
   - `≥ 0.65` → **moderate**
   - `< 0.65` → **borderline**
6. The response also includes:
   - **Signals** — plain-language status (good / watch / risk) for credit score, debt-to-income, past defaults, loan-to-value, and loan-to-income.
   - **Notes** — warnings when an input falls outside the range the model was trained on (e.g. income above the training max).

---

## 🔍 Key Findings & Insights

### Top feature importances (from the model)

| Feature | Importance |
|---|---|
| `credit_score` | 0.265 |
| `debt_to_income` | 0.225 |
| `interest_rate` | 0.121 |
| `loan_term_months` | 0.076 |
| `proposed_emi` | 0.071 |
| `past_defaults` | 0.062 |
| `loan_to_income` | 0.050 |
| `loan_to_value` | 0.037 |

**Takeaways:**
- **Credit score** and **debt-to-income ratio** together drive ~49% of every decision — the strongest predictors, mirroring real-world underwriting.
- **Interest rate** and **loan term** matter significantly because they directly determine the EMI burden.
- Demographic features (`gender`, `married`, `area_type`, `self_employed`) carry near-zero importance, meaning the model's decisions are income/credit-driven rather than profile-driven.
- A past default has a measurable but not dominant effect (~6%), consistent with credit-score already capturing much of that risk.

---

## ⚠️ Limitations & Disclaimer

- **Synthetic data:** the 100,000-row dataset is synthetic, so the model does not reflect real borrower behavior or lender policy.
- **No production hardening:** the app runs with `debug=False` but is not secured (no auth, rate limiting, or CORS configuration) and should not be exposed publicly.
- **scikit-learn coupling:** the pickle is tied to scikit-learn 1.7.2; upgrades require retraining.
- **No real-time data:** predictions are based solely on the 19 static inputs; there is no integration with credit bureaus or live bank data.
- **Not financial advice:** this is a learning/demo project. Do not use it for actual lending decisions.

---

## 📝 License

For educational and demonstration purposes.
