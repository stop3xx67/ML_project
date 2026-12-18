from fastapi import FastAPI
from schemas import FeatureVectorChurn, PredictionResponseChurn, TrainingConfigChurn

from dataset import load_dataset
from preprocessing import prepare_data, split_data

from training import train_churn_model
from sklearn.metrics import f1_score, accuracy_score
from fastapi import HTTPException

from models.model_storage import save_churn_model, load_churn_model
from datetime import datetime

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import numpy as np



app = FastAPI()

app.state.model_data = load_churn_model("models/churn_model.joblib")

try:
    df = load_dataset("data/churn_dataset (2).csv")
    X, y = prepare_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

except FileNotFoundError:
    raise HTTPException(status_code=500, detail="Dataset not found")


@app.get("/")
def first_task():
    return {"message": "ml churn service is running"}


@app.post("/predict", response_model=PredictionResponseChurn | list[PredictionResponseChurn])
def predict(data: FeatureVectorChurn | list[FeatureVectorChurn]):
    model_data = app.state.model_data

    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    model = model_data['model']

    is_single = isinstance(data, FeatureVectorChurn)

    if is_single:
        data = [data]

    data = [item.model_dump() for item in data]

    df = pd.DataFrame(data).replace({None: np.nan})

    df = df[model.feature_names_in_.tolist()]

    prediction = model.predict(df)
    probabilities = model.predict_proba(df)

    res = []

    for pred, probability in zip(prediction, probabilities):
        res.append(
            PredictionResponseChurn(
                prediction=pred,
                probabilities=probability.tolist()
                )
            )

    if is_single:
        return res[0]
    return res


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


@app.post("/model/train")
def train_model(config: TrainingConfigChurn):
    if X_train is None or y_train is None or X_train.empty or y_train.empty:
        raise HTTPException(status_code=400, detail="Training data not available.")

    model = train_churn_model(
        X_train,
        y_train, 
        config
        )
    
    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)
    f1 = f1_score(y_test, prediction)

    metrics = {
        'accuracy': accuracy,
        'f1': f1
        }

    model_data = {
        'model': model,
        'metrics': metrics,
        'trained_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_type': config.model_type,
        'hyperparameters': config.hyperparameters,
        }

    save_churn_model(model_data, "models/churn_model.joblib")
    app.state.model_data = model_data

    return metrics


@app.get("/model/status")
def get_model_info():
    data = app.state.model_data or {}

    model_info = {
        "model_status": app.state.model_data is not None,
        "trained_at": data.get("trained_at"),
        "metrics": data.get("metrics"),
        "model_type": data.get("model_type"),
        "hyperparameters": data.get("hyperparameters")
    }

    return model_info


@app.get("/model/schema")
def get_features():
    schema = FeatureVectorChurn.model_json_schema()

    res = dict()

    for key, value in schema['properties'].items():
        if 'anyOf' in value:
            res[key] = [item['type'] for item in value['anyOf']]
        else:
            res[key] = [value['type']]

    return res  
