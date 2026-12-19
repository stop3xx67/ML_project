from ml.preprocessing import prepare_data, split_data
from ml.training import train_churn_model
from schemas.churn import TrainingConfigChurn


def test_train_churn_model(sample_dataset):
    X, y = prepare_data(sample_dataset)

    X_train, X_test, y_train, _ = split_data(X, y)

    config = TrainingConfigChurn(
        model_type="logreg", hyperparameters={"max_iter": 1000}
    )

    model = train_churn_model(X_train, y_train, config)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)

    assert len(predictions) == len(X_test)
    assert set(predictions).issubset({0, 1})
    assert probabilities.shape == (len(X_test), 2)
