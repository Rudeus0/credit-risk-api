# Credit Risk API

A REST API that estimates whether a loan applicant is a bad credit risk and returns an approve or reject decision based on the cost of each kind of mistake.

**Stack:** Python 3.12, scikit-learn, pandas, FastAPI, Pydantic, pytest, Docker, GitHub Actions

**Live docs:** https://credit-risk-api-a99j.onrender.com/docs (free tier: the first request is slow)

## Problem

A lender can make two mistakes, and they do not cost the same:

| Mistake | Cost |
|---|---|
| Approving an applicant who turns out bad | 5 |
| Rejecting an applicant who would have repaid | 1 |

These costs come from the dataset's cost matrix. Accuracy ignores this difference, and with 70% good loans, approving everyone already scores 70%.

## Data

German Credit data (UCI Statlog, Kaggle copy): 1,000 applicants, 700 good and 300 bad.
The model uses 18 features: 7 numeric and 11 categorical.

`personal_status` (includes sex) and `foreign_worker` are excluded. Including them changed cross-validated ROC-AUC only from 0.769 to 0.775. `age` is still used, which a real lender would need to review.

## Method

1. Stratified 80/20 train and test split (seed 42).
2. One `Pipeline`: `StandardScaler` for numbers, `OneHotEncoder` for categories, then the classifier. Preprocessing is fitted on training folds only.
3. Models compared with 5-fold cross-validation repeated 3 times, on the training split only.
4. Threshold chosen on out-of-fold training predictions to minimise total cost.
5. Final evaluation on the 200-row test set, with bootstrap 95% intervals.

## Model comparison

| Model | ROC-AUC (cross-validation) |
|---|---|
| Random forest | 0.783 ± 0.037 |
| Histogram gradient boosting | 0.775 ± 0.034 |
| **Logistic regression (selected)** | **0.769 ± 0.047** |
| Baseline: logistic regression, 7 numeric features | 0.624 ± 0.039 |

Logistic regression is within one standard deviation of the best model and is the easiest to explain.

## Test results (200 rows, 60 bad)

| Metric | Value |
|---|---|
| ROC-AUC | 0.803 (95% interval 0.73 to 0.87); baseline 0.687 |
| Recall on bad loans | 0.87 (95% interval 0.78 to 0.95) |
| Precision on bad loans | 0.40 |
| Brier score | 0.155 |

| At threshold 0.15 | Predicted good | Predicted bad |
|---|---|---|
| Actually good | 61 | 79 |
| Actually bad | 8 | 52 |

| Policy | Total cost |
|---|---|
| Model at 0.15 | **119** |
| Reject everyone | 140 |
| Model at 0.5 | 152 |
| Approve everyone | 300 |

**Trade-off:** the model rejects 131 of 200 applicants. It is much cheaper than approving everyone (60% less) but only 15% cheaper than rejecting everyone.

## API

| Endpoint | Purpose |
|---|---|
| `GET /health` | Status and model version |
| `POST /predict` | Score one applicant |

Invalid requests get a `422`: a missing or unknown field, an unknown category, a wrong type, or a number out of range.

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d '{"duration":6,"credit_amount":1169,"installment_commitment":4,"residence_since":4,"age":67,"existing_credits":2,"num_dependents":1,"checking_status":"<0","credit_history":"critical/other existing credit","purpose":"radio/tv","savings_status":"no known savings","employment":">=7","other_parties":"none","property_magnitude":"real estate","other_payment_plans":"none","housing":"own","job":"skilled","own_telephone":"yes"}'
```

Response:

```json
{
  "prediction": 0,
  "risk": "good",
  "probability_bad": 0.0465,
  "threshold": 0.14999999999999997,
  "model_version": "logreg-20261230"
}
```

## Run locally

```bash
pip install -r requirements-dev.txt
python -m scripts.compare_models   # cross-validation table
python main.py                     # train, evaluate, save model and metrics
python -m pytest -q
uvicorn app.main:app --reload      # http://127.0.0.1:8000/docs
```

With Docker:

```bash
docker build -t credit-risk-api .
docker run --rm -p 8000:8000 credit-risk-api
```

## Project structure

```
app/main.py               API endpoints
app/schemas.py            request and response validation
src/schema.py             column names shared by training and tests
src/train.py              pipeline, threshold, evaluation
scripts/                  model comparison and category listing
tests/                    API tests and cost-function tests
results/                  saved metrics
main.py                   runs training
```

## Limits

- Small, old benchmark dataset. Not suitable for real lending decisions.
- Probabilities are only roughly calibrated, especially for low-risk applicants.
- No fairness analysis beyond excluding two columns.
- The saved model is trained on 80% of the data.
- No monitoring for data drift.

## How this was built
Built with help from AI tools. I ran and tested the code.