from fastapi import FastAPI
from schemas import FeatureVectorChurn

from dataset import load_dataset


app = FastAPI()
df = load_dataset("data/churn_dataset (2).csv")


@app.get("/")
def first_task():
    return {"message": "ml churn service is running"}


@app.post("/predict")
def predict(data: FeatureVectorChurn):
    return data


@app.get("/dataset/preview")
def get_n_rows(n: int = 5):
    return df.head(n).to_dict(orient='records')


@app.get("/dataset/info")
def get_info():
    data = {
        'row_count': df.shape[0],
        'column_count': df.shape[1],
        'columns': df.columns.drop('churn').to_list(),
        'churn_distribution': df['churn'].value_counts().to_dict()
        }

    return data
