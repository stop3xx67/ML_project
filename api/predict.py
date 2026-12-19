import logging

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Request

from core.exceptions import ModelPredictionError
from schemas.churn import ErrorResponse, FeatureVectorChurn, PredictionResponseChurn

router = APIRouter(tags=["Prediction"])

logger = logging.getLogger(__name__)


@router.post(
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
                                "msg": "Input should be a valid number",
                            }
                        ],
                    }
                }
            },
        },
        503: {
            "model": ErrorResponse,
            "description": "Model not loaded",
            "content": {
                "application/json": {
                    "example": {
                        "code": 503,
                        "message": "HTTP error",
                        "details": "Model not loaded",
                    }
                }
            },
        },
        500: {
            "model": ErrorResponse,
            "description": "Prediction failed",
            "content": {
                "application/json": {
                    "example": {
                        "code": 500,
                        "message": "Prediction failed",
                        "details": None,
                    }
                }
            },
        },
    },
)
def predict(data: FeatureVectorChurn | list[FeatureVectorChurn], request: Request):
    logger.info("Prediction request received")

    model_data = request.app.state.model_data

    if model_data is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    model = model_data["model"]

    is_single = isinstance(data, FeatureVectorChurn)

    if is_single:
        data = [data]

    data = [item.model_dump() for item in data]

    if not data:
        raise HTTPException(status_code=422, detail="Empty data")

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
            PredictionResponseChurn(prediction=pred, probabilities=probability.tolist())
        )

    if is_single:
        return res[0]
    return res
