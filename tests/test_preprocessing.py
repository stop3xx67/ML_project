import pandas as pd

from ml.preprocessing import prepare_data, split_data


def test_prepare_data():
    df = pd.DataFrame(
        {"monthly_fee": [50, 100], "usage_hours": [120, 30], "churn": [0, 1]}
    )

    X, y = prepare_data(df)

    assert "churn" not in X.columns
    assert X.columns.tolist() == ["monthly_fee", "usage_hours"]
    assert y.name == "churn"
    assert y.tolist() == [0, 1]
    assert len(X) == len(y) == len(df)


def test_split_data():
    df = pd.DataFrame(
        {
            "monthly_fee": list(range(20)),
            "usage_hours": list(range(20, 40)),
            "churn": [0, 1] * 10,
        }
    )

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) == 16
    assert len(X_test) == 4
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    assert set(X_train.index).isdisjoint(X_test.index)

    assert y_train.value_counts().to_dict() == {0: 8, 1: 8}
    assert y_test.value_counts().to_dict() == {0: 2, 1: 2}
