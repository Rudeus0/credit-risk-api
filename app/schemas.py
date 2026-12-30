from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Paste the output of `python -m scripts.print_literals` here (and check the bounds below
# against its min/max table). tests/test_api.py fails if these drift from the trained model.
CheckingStatus = Literal["<0", "0<=X<200", ">=200", "no checking"]
CreditHistory = Literal[
    "all paid",
    "critical/other existing credit",
    "delayed previously",
    "existing paid",
    "no credits/all paid",
]
Purpose = Literal[
    "business",
    "domestic appliance",
    "education",
    "furniture/equipment",
    "new car",
    "other",
    "radio/tv",
    "repairs",
    "retraining",
    "used car",
]
SavingsStatus = Literal[
    "100<=X<500", "500<=X<1000", "<100", ">=1000", "no known savings"
]
Employment = Literal["1<=X<4", "4<=X<7", "<1", ">=7", "unemployed"]
OtherParties = Literal["co applicant", "guarantor", "none"]
PropertyMagnitude = Literal["car", "life insurance", "no known property", "real estate"]
OtherPaymentPlans = Literal["bank", "none", "stores"]
Housing = Literal["for free", "own", "rent"]
Job = Literal[
    "high qualif/self emp/mgmt",
    "skilled",
    "unemp/unskilled non res",
    "unskilled resident",
]
OwnTelephone = Literal["none", "yes"]


class CreditApplication(BaseModel):
    # extra="forbid": sending a column the model does not use (e.g. personal_status) is a 422.
    model_config = ConfigDict(extra="forbid")

    duration: int = Field(gt=0, le=120, description="Loan duration in months")
    credit_amount: float = Field(gt=0)
    installment_commitment: int = Field(ge=1, le=4)
    residence_since: int = Field(ge=1, le=4)
    age: int = Field(ge=18, le=100)
    existing_credits: int = Field(ge=0, le=10)
    num_dependents: int = Field(ge=0, le=10)
    checking_status: CheckingStatus
    credit_history: CreditHistory
    purpose: Purpose
    savings_status: SavingsStatus
    employment: Employment
    other_parties: OtherParties
    property_magnitude: PropertyMagnitude
    other_payment_plans: OtherPaymentPlans
    housing: Housing
    job: Job
    own_telephone: OwnTelephone


class Prediction(BaseModel):
    prediction: int = Field(
        description="1 = high risk (reject), 0 = low risk (approve)"
    )
    risk: Literal["good", "bad"]
    probability_bad: float
    threshold: float
    model_version: str
