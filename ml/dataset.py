import logging

import numpy as np
import pandas as pd
from fastapi import HTTPException

from core.exceptions import DataPreparationError
from ml.preprocessing import prepare_data, split_data
from schemas.churn import DatasetRowChurn

logger = logging.getLogger(__name__)


def load_dataset(file_name: str) -> pd.DataFrame:
    try:
        data = pd.read_csv(file_name)
    except FileNotFoundError:
        raise FileNotFoundError(f"File {file_name} not found.")

    data = data.astype(object).where(data.notna(), None)

    list_of_dicts = data.to_dict(orient="records")
    checked_dicts = []

    for row in list_of_dicts:
        obj = DatasetRowChurn(**row)
        checked_dicts.append(obj.model_dump())

    df = pd.DataFrame(checked_dicts).replace({None: np.nan})
    return df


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
