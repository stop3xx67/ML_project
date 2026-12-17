from fastapi import FastAPI
from schemas import FeatureVectorChurn

from dataset import load_dataset
from preprocessing import prepare_data, split_data



app = FastAPI()
df = load_dataset("data/churn_dataset (2).csv")

X, y = prepare_data(df)
X_train, X_test, y_train, y_test = split_data(X, y)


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


@app.get("/dataset/split-info")
def get_split_info():
    data = {
        'train_size': X_train.shape[0],
        'test_size': X_test.shape[0],
        'train_churn_distribution': y_train.value_counts(normalize=True).to_dict(), 
        'test_churn_distribution': y_test.value_counts(normalize=True).to_dict()
        }

    return data