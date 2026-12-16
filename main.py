from fastapi import FastAPI
from schemas import DatasetRowChurn, FeatureVectorChurn


app = FastAPI()


@app.get("/")
def first_task():
    return {"message": "ml churn service is running"}


@app.post("/predict")
def predict(data: FeatureVectorChurn):
    return data

