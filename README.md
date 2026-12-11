# Credit Risk API

End-to-end ML system — data → features → model → REST API → deployed to production.

## Live API
**https://credit-risk-api-a99j.onrender.com/docs**

Test the `/predict` endpoint directly in your browser.

> Note: Free tier spins down after inactivity — first request may take ~30 seconds to wake up.

---

## What This Project Demonstrates

| Skill | Implementation |
|-------|---------------|
| ML Pipeline | scikit-learn `Pipeline([scaler, model])` — preprocessing + training in one object |
| Model Persistence | `joblib.dump/load` — save and reload trained pipeline |
| REST API | FastAPI `/predict` endpoint with Pydantic input validation |
| Production Deployment | Render — live HTTPS URL, auto-deploys on git push |
| Modular Code | `src/train.py` → `app/main.py` — separated concerns |

---

## Project Structure

```
credit-risk-api/
├── app/
│   ├── __init__.py
│   └── main.py           FastAPI app with /predict endpoint
├── data/
│   └── credit_customers.csv
├── models/
│   └── model.pkl         trained Pipeline (scaler + model)
├── src/
│   └── train.py          load, features, split, pipeline, train, save
├── tests/
│   └── test_predict.py
├── main.py               orchestrator: runs full training pipeline
├── requirements.txt
├── render.yaml           Render deployment config
├── .gitignore
└── README.md
```

---

## Dataset

- **Source:** German Credit Risk dataset (ppb00x/credit-risk-customers on Kaggle)
- **Size:** 1,000 rows × 21 columns
- **Target:** `class` — good=0 (no default), bad=1 (defaulted)
- **Features used:** 7 numeric columns (duration, credit_amount, installment_commitment, residence_since, age, existing_credits, num_dependents)

---

## Model

```
Pipeline:
  Step 1 → StandardScaler    — standardizes features to mean=0, std=1
  Step 2 → LogisticRegression — binary classification (good/bad loan)

Advantage over P7:
  Pipeline saves scaler + model as one object — no separate scaler.pkl
  Prevents data leakage — scaler fitted only on training data
```

---

## API Endpoints

### GET /
Health check — confirms API is running.

```json
{
  "title": "Credit Risk API",
  "status": "running"
}
```

### POST /predict
Accepts loan applicant data, returns risk prediction.

**Input:**
```json
{
  "duration": 12,
  "credit_amount": 3000,
  "installment_commitment": 2,
  "residence_since": 3,
  "age": 30,
  "existing_credits": 1,
  "num_dependents": 1
}
```

**Output:**
```json
{
  "prediction": 0,
  "risk": "good",
  "probability": 0.1752
}
```

| Field | Description |
|-------|-------------|
| prediction | 0 = good loan, 1 = bad loan |
| risk | "good" or "bad" |
| probability | probability of default (0.0 to 1.0) |

---

## Test Results

| Input Profile | Prediction | Probability |
|---------------|------------|-------------|
| Short loan, low amount, mid age | good | 0.18 |
| Long loan, high amount, young age | bad | 0.75 |

---

## What's New vs P7 (Credit Risk Classifier)

| P7 | P11 |
|----|-----|
| Jupyter notebook + src pipeline | REST API endpoint |
| Manual scaler + model separately | sklearn Pipeline — one object |
| Results printed to terminal | JSON response to any client |
| Local only | Deployed — live HTTPS URL |
| No deployment | Render deployment with auto-redeploy |

---

## How to Run Locally

```bash
git clone https://github.com/Rudeus0/credit-risk-api.git
cd credit-risk-api

python -m venv .venv
.venv\Scripts\activate      # Windows
source .venv/bin/activate   # Mac/Linux

pip install -r requirements.txt

# Train and save model
python main.py

# Start API server
uvicorn app.main:app --reload

# Open in browser
http://127.0.0.1:8000/docs
```

---

## Bugs Fixed During Development

### Bug 1 — Pipeline instance vs class
```python
# WRONG
Pipeline.fit(X_train, y_train)

# CORRECT
pipeline.fit(X_train, y_train)
```

### Bug 2 — Wrong API endpoint path
```python
# WRONG
@app.post("/models/model.pkl")

# CORRECT
@app.post("/predict")
```

### Bug 3 — Data not found on Render
```
models/ and data/ were gitignored — Render couldn't find CSV
Fix: committed data/credit_customers.csv directly for deployment
```

### Bug 4 — Path() vs path()
```python
# WRONG — lowercase string, not pathlib class
path("models").mkdir(exist_ok=True)

# CORRECT
Path("models").mkdir(exist_ok=True)
```

---

## Tech Stack

- Python 3.12
- scikit-learn — Pipeline, StandardScaler, LogisticRegression
- FastAPI — REST API framework
- Pydantic — input validation
- Uvicorn — ASGI server
- joblib — model serialization
- pandas — data manipulation
- Render — deployment platform
