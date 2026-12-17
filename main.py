
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np

app = FastAPI()

# Load model
artifacts = joblib.load("bank_marketing_dt.pkl")

model = artifacts["model"]
encoder = artifacts["encoder"]

numeric_columns = artifacts["numeric_columns"]
categorical_columns = artifacts["categorical_columns"]


class BankData(BaseModel):
    age: int
    job: str
    marital: str
    education: str
    default: str
    balance: int
    housing: str
    loan: str
    contact: str
    day: int
    month: str
    duration: int
    campaign: int
    pdays: int
    previous: int
    poutcome: str


@app.get("/")
def home():
    return {"message": "Bank Marketing Prediction API is running!"}


@app.post("/predict")
def predict(data: BankData):
    input_data = pd.DataFrame([data.model_dump()])

    input_numeric = input_data[numeric_columns]
    input_categorical = input_data[categorical_columns]

    encoded_data = encoder.transform(input_categorical)

    final_data = np.concatenate(
        [input_numeric.to_numpy(), encoded_data],
        axis=1
    )

    prediction = model.predict(final_data)[0]

    return {"prediction": prediction}
