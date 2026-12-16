import pandas as pd
from schemas import DatasetRowChurn


def load_dataset(file_name: str) -> pd.DataFrame:
    data = pd.read_csv(file_name)

    list_of_dicts = data.to_dict(orient='records')
    checked_dicts = list()

    for row in list_of_dicts:
        obj = DatasetRowChurn(**row)
        checked_dicts.append(obj.model_dump())

    df = pd.DataFrame(checked_dicts)
    return df
