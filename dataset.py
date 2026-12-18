import pandas as pd
from schemas import DatasetRowChurn
import numpy as np


def load_dataset(file_name: str) -> pd.DataFrame:
    try:
        data = pd.read_csv(file_name)
    except FileNotFoundError:
        raise FileNotFoundError(f"File {file_name} not found.")

    data = data.astype(object).where(data.notna(), None)

    list_of_dicts = data.to_dict(orient='records')
    checked_dicts = list()

    for row in list_of_dicts:
        obj = DatasetRowChurn(**row)
        checked_dicts.append(obj.model_dump())

    df = pd.DataFrame(checked_dicts).replace({None: np.nan})
    return df
