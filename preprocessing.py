import pandas as pd
from sklearn.model_selection import train_test_split


NUMERICAL_FEATURES = [
    "monthly_fee",
    "usage_hours",
    "support_requests",
    "account_age_months",
    "failed_payments",
    "autopay_enabled"
]

CATEGORICAL_FEATURES = [
    "region",
    "device_type",
    "payment_method"
]


def prepare_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.drop('churn', axis=1)
    y = df['churn']

    return X, y


def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
        )

    return X_train, X_test, y_train, y_test

    


