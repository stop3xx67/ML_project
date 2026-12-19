from fastapi import FastAPI
from schemas import FeatureVectorChurn, PredictionResponseChurn, TrainingConfigChurn, ErrorResponse
from service_exceptions import ModelPredictionError, DataPreparationError

from dataset import load_dataset
from preprocessing import prepare_data, split_data

from training import train_churn_model
from sklearn.metrics import f1_score, accuracy_score
from fastapi import HTTPException

from models.model_storage import save_churn_model, load_churn_model
from datetime import datetime

import pandas as pd
import numpy as np

from fastapi.responses import JSONResponse
from fastapi import Request

from fastapi.exceptions import RequestValidationError
from typing import Literal

import logging


app = FastAPI()


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)


app.state.model_data = load_churn_model("models/churn_model.joblib")
app.state.history = []


@app.exception_handler(HTTPException)
def http_exception_handler(request: Request, exc: HTTPException):

    logger.warning(
    "HTTP error. Path: %s, status: %d",
    request.url.path,
    exc.status_code
    )

    error = ErrorResponse(
        code=exc.status_code,
        message="HTTP error",
        details=exc.detail
        )

    return JSONResponse(
        status_code=exc.status_code,
        content=error.model_dump()
        )


@app.exception_handler(RequestValidationError)
def request_exception_handler(request: Request, exc: RequestValidationError):

    logger.warning(
    "Validation error. Path: %s",
    request.url.path
    )

    error = ErrorResponse(
        code=422,
        message="Validation error",
        details=exc.errors()
        )

    return JSONResponse(
        status_code=422,
        content=error.model_dump()
        )


@app.exception_handler(ModelPredictionError)
def prediction_exception_handler(request: Request, exc: ModelPredictionError):

    logger.error(
    "Prediction error. Path: %s, error: %s",
    request.url.path,
    str(exc)
    )

    error = ErrorResponse(
        code=500,
        message=str(exc),
        details=None
        )

    return JSONResponse(
        status_code=500,
        content=error.model_dump()
        )


@app.exception_handler(DataPreparationError)
def preparation_exception_hander(request: Request, exc: DataPreparationError):

    logger.error(
    "Data preparation error. Path: %s, error: %s",
    request.url.path,
    str(exc)
    )

    error = ErrorResponse(
        code=500,
        message=str(exc),
        details=None
        )

    return JSONResponse(
        status_code=500,
        content=error.model_dump()
        )


def get_dataset():
    logger.info("Loading churn dataset")

    try:
        df = load_dataset("data/churn_dataset (2).csv")

    except FileNotFoundError:
        logger.error("Dataset not found")
        raise HTTPException(status_code=500, detail="Dataset not found")

    except pd.errors.EmptyDataError:
        logger.error("Dataset is empty")
        raise HTTPException(status_code=422, detail="Dataset is empty")

    if df.empty:
        logger.error("Dataset contains no rows")
        raise HTTPException(status_code=422, detail="Dataset is empty")

    logger.info("Dataset loaded successfully. Rows: %d", len(df))

    return df


def get_data_split():
    df = get_dataset()

    try:
        X, y = prepare_data(df)
        X_train, X_test, y_train, y_test = split_data(X, y)
        return X_train, X_test, y_train, y_test
    except (ValueError, KeyError):
        raise DataPreparationError("Error preparing data")


@app.get("/")
def first_task():
    return {"message": "ml churn service is running"}


@app.post(
    "/predict",
    response_model=PredictionResponseChurn | list[PredictionResponseChurn],
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Validation error",
            "content": {
                "application/json": {
                    "example": {
                        "code": 422,
                        "message": "Validation error",
                        "details": [
                            {
                                "type": "float_parsing",
                                "loc": ["body", "monthly_fee"],
                                "msg": "Input should be a valid number"
                            }
                        ]
                    }
                }
            }
        },
        503: {
            "model": ErrorResponse,
            "description": "Model not loaded",
            "content": {
                "application/json": {
                    "example": {
                        "code": 503,
                        "message": "HTTP error",
                        "details": "Model not loaded"
                    }
                }
            }
        },
        500: {
            "model": ErrorResponse,
            "description": "Prediction failed",
            "content": {
                "application/json": {
                    "example": {
                        "code": 500,
                        "message": "Prediction failed",
                        "details": None
                    }
                }
            }
        }
    }
)
def predict(data: FeatureVectorChurn | list[FeatureVectorChurn]):

    logger.info("Prediction request received")

    model_data = app.state.model_data

    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    model = model_data['model']

    is_single = isinstance(data, FeatureVectorChurn)

    if is_single:
        data = [data]

    data = [item.model_dump() for item in data]

    df = pd.DataFrame(data).replace({None: np.nan})

    logger.info("Processing %d samples", len(df))

    df = df[model.feature_names_in_.tolist()]

    try:
        prediction = model.predict(df)
        probabilities = model.predict_proba(df)

        logger.info("Prediction completed successfully")

    except ValueError:
        raise ModelPredictionError("Prediction failed")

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
    df = get_dataset()
    return df.head(n).to_dict(orient='records')


@app.get("/dataset/info")
def get_info():
    df = get_dataset()

    data = {
        'row_count': df.shape[0],
        'column_count': df.shape[1],
        'columns': df.columns.drop('churn').to_list(),
        'churn_distribution': df['churn'].value_counts().to_dict()
        }

    return data


@app.get("/dataset/split-info")
def get_split_info():
    X_train, X_test, y_train, y_test = get_data_split()
    
    data = {
        'train_size': X_train.shape[0],
        'test_size': X_test.shape[0],
        'train_churn_distribution': y_train.value_counts(normalize=True).to_dict(), 
        'test_churn_distribution': y_test.value_counts(normalize=True).to_dict()
        }

    return data


@app.post(
    "/model/train",
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Validation error or empty dataset",
            "content": {
                "application/json": {
                    "example": {
                        "code": 422,
                        "message": "HTTP error",
                        "details": "Dataset is empty"
                    }
                }
            }
        },
        500: {
            "model": ErrorResponse,
            "description": "Dataset or data preparation error",
            "content": {
                "application/json": {
                    "example": {
                        "code": 500,
                        "message": "Error preparing data",
                        "details": None
                    }
                }
            }
        }
    }
)
def train_model(config: TrainingConfigChurn):

    logger.info(
    "Starting model training. Model type: %s, hyperparameters: %s",
    config.model_type,
    config.hyperparameters
    )
    
    X_train, X_test, y_train, y_test = get_data_split()

    logger.info(
    "Data split completed. Train size: %d, test size: %d",
    len(X_train),
    len(X_test)
    )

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

    logger.info(
    "Model training completed. Accuracy: %.4f, F1: %.4f",
    accuracy,
    f1
    )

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

    model_config = {
        'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'model_type': config.model_type,
        'hyperparameters': config.hyperparameters,
        'metrics': metrics
        }


    save_churn_model(model_data, "models/churn_model.joblib")

    logger.info("Model saved successfully")

    app.state.model_data = model_data
    app.state.history.append(model_config)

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


@app.get('/model/metrics')
def get_lastmodel_metrics(show_last_5: bool = False, model_type: Literal["logreg", "random_forest"] | None = None):
    models = app.state.history

    if model_type is not None:
        models = [model for model in models if model["model_type"] == model_type]

    if not models:
        raise HTTPException(status_code=404, detail="No training history")
    
    if show_last_5:
        data = models[-5:]
    else:
        data = models[-1:]

    result = [item['metrics'] for item in data]
    
    return result


@app.get('/health')
def health_check():
    model_loaded = app.state.model_data is not None

    try:
        get_dataset()
        dataset_loaded = True
    except HTTPException:
        dataset_loaded = False

    return {
        'status': 'ok' if model_loaded and dataset_loaded else 'degraded',
        'model': model_loaded,
        'dataset': dataset_loaded
        }



