from fastapi import APIRouter

from ml.dataset import get_data_split, get_dataset

router = APIRouter(prefix="/dataset", tags=["Dataset"])


@router.get("/preview")
def get_n_rows(n: int = 5):
    df = get_dataset()
    return df.head(n).to_dict(orient="records")


@router.get("/info")
def get_info():
    df = get_dataset()

    data = {
        "row_count": df.shape[0],
        "column_count": df.shape[1],
        "columns": df.columns.drop("churn").to_list(),
        "churn_distribution": df["churn"].value_counts().to_dict(),
    }

    return data


@router.get("/split_info")
def get_split_info():
    X_train, X_test, y_train, y_test = get_data_split()

    data = {
        "train_size": X_train.shape[0],
        "test_size": X_test.shape[0],
        "train_churn_distribution": y_train.value_counts(normalize=True).to_dict(),
        "test_churn_distribution": y_test.value_counts(normalize=True).to_dict(),
    }

    return data
