import logging
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from sklearn.metrics import accuracy_score, f1_score

from ml.dataset import get_data_split
from ml.model_storage import save_churn_model
from ml.training import train_churn_model
from schemas.churn import ErrorResponse, FeatureVectorChurn, TrainingConfigChurn

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/model", tags=["Model"])


@router.post(
    "/train",
    responses={
        422: {
            "model": ErrorResponse,
            "description": "Validation error or empty dataset",
            "content": {
                "application/json": {
                    "example": {
                        "code": 422,
                        "message": "HTTP error",
                        "details": "Dataset is empty",
                    }
                }
            },
        },
        500: {
            "model": ErrorResponse,
            "description": "Dataset or data preparation error",
            "content": {
                "application/json": {
                    "example": {
                        "code": 500,
                        "message": "Error preparing data",
                        "details": None,
                    }
                }
            },
        },
    },
)
def train_model(config: TrainingConfigChurn, request: Request):

    logger.info(
        "Starting model training. Model type: %s, hyperparameters: %s",
        config.model_type,
        config.hyperparameters,
    )

    X_train, X_test, y_train, y_test = get_data_split()

    logger.info(
        "Data split completed. Train size: %d, test size: %d", len(X_train), len(X_test)
    )

    if X_train is None or y_train is None or X_train.empty or y_train.empty:
        raise HTTPException(status_code=400, detail="Training data not available.")

    model = train_churn_model(X_train, y_train, config)

    prediction = model.predict(X_test)

    accuracy = accuracy_score(y_test, prediction)
    f1 = f1_score(y_test, prediction)

    logger.info("Model training completed. Accuracy: %.4f, F1: %.4f", accuracy, f1)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    metrics = {"accuracy": accuracy, "f1": f1}

    model_data = {
        "model": model,
        "metrics": metrics,
        "trained_at": timestamp,
        "model_type": config.model_type,
        "hyperparameters": config.hyperparameters,
    }

    model_config = {
        "timestamp": timestamp,
        "model_type": config.model_type,
        "hyperparameters": config.hyperparameters,
        "metrics": metrics,
    }

    save_churn_model(model_data, "models/churn_model.joblib")

    logger.info("Model saved successfully")

    request.app.state.model_data = model_data
    request.app.state.history.append(model_config)

    return metrics


@router.get("/status")
def get_model_info(request: Request):
    data = request.app.state.model_data or {}

    model_info = {
        "model_status": request.app.state.model_data is not None,
        "trained_at": data.get("trained_at"),
        "metrics": data.get("metrics"),
        "model_type": data.get("model_type"),
        "hyperparameters": data.get("hyperparameters"),
    }

    return model_info


@router.get("/schema")
def get_features():
    schema = FeatureVectorChurn.model_json_schema()

    res = {}

    for key, value in schema["properties"].items():
        if "anyOf" in value:
            res[key] = [item["type"] for item in value["anyOf"]]
        else:
            res[key] = [value["type"]]

    return res


@router.get("/metrics")
def get_lastmodel_metrics(
    request: Request,
    show_last_5: bool = False,
    model_type: Literal["logreg", "random_forest"] | None = None,
):
    models = request.app.state.history

    if model_type is not None:
        models = [model for model in models if model["model_type"] == model_type]

    if not models:
        raise HTTPException(status_code=404, detail="No training history")

    if show_last_5:
        data = models[-5:]
    else:
        data = models[-1:]

    result = [item["metrics"] for item in data]

    return result
