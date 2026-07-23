from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

app = FastAPI(
    title="Loan Default Prediction API",
    version="1.0"
)

# Load Model
model = joblib.load("best_model.pkl")


class LoanRequest(BaseModel):

    Income: float
    LoanAmount: float
    InterestRate: float
    Estimated_Monthly_Payment: float
    Credit_Risk_Interaction: float
    CreditScore: float
    DTIRatio: float
    Employment_Stability_Ratio: float
    Age: int
    MonthsEmployed: int
    LoanPurpose: int
    NumCreditLines: int


@app.get("/")
def home():

    return {
        "message": "Loan Default Prediction API Running"
    }


@app.post("/predict")
def predict(data: LoanRequest):

    df = pd.DataFrame([data.dict()])

    prediction = int(model.predict(df)[0])

    probability = float(model.predict_proba(df)[0][1])

    return {
        "prediction": prediction,
        "probability": probability
    }