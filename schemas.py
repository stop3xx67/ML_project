from pydantic import BaseModel
from typing import Any, Literal


class FeatureVectorChurn(BaseModel):
    monthly_fee: float | None
    usage_hours: float | None
    support_requests: int | None
    account_age_months: int | None
    failed_payments: int | None
    region: str | None
    device_type: str | None
    payment_method: str | None
    autopay_enabled: int | None
    model_config = {
        'json_schema_extra': {
            'example': {
               'monthly_fee': 50.0,
                'usage_hours': 100.0,
                'support_requests': 2,
                'account_age_months': 12,
                'failed_payments': 0,
                'region': 'North America',
                'device_type': 'Smartphone',
                'payment_method': 'Credit Card',
                'autopay_enabled': 1
            }
        },
        'extra': 'forbid'
    }


class DatasetRowChurn(FeatureVectorChurn):
    churn: int


class PredictionResponseChurn(BaseModel):
    prediction: int
    probabilities: list[float]
    model_config = {
        'json_schema_extra': {
            'example': {
                'prediction': 1,
                'probabilities': [0.15, 0.85]
                }
            }
        }


class TrainingConfigChurn(BaseModel):
    model_type: Literal['logreg', 'random_forest']
    hyperparameters: dict[str, Any]


class ErrorResponse(BaseModel):
    code: int
    message: str
    details: str | list[dict[str, Any]] | None
    