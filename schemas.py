from pydantic import BaseModel
from typing import Any, Literal


class FeatureVectorChurn(BaseModel):
    monthly_fee: float
    usage_hours: float
    support_requests: int
    account_age_months: int
    failed_payments: int
    region: str
    device_type: str
    payment_method: str
    autopay_enabled: int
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
        }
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
    