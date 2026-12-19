import pandas as pd
import pytest


@pytest.fixture
def sample_dataset():
    return pd.DataFrame(
        {
            "monthly_fee": [30, 90] * 10,
            "usage_hours": [120, 10] * 10,
            "support_requests": [0, 5] * 10,
            "account_age_months": [24, 2] * 10,
            "failed_payments": [0, 3] * 10,
            "autopay_enabled": [1, 0] * 10,
            "region": ["Europe", "North America"] * 10,
            "device_type": ["Smartphone", "Desktop"] * 10,
            "payment_method": ["card", "cash"] * 10,
            "churn": [0, 1] * 10,
        }
    )
