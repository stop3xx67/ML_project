from fastapi.testclient import TestClient
from main import app
import pytest


@pytest.fixture
def client(sample_dataset, tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "models").mkdir()

    sample_dataset.to_csv(
        tmp_path / "data/churn_dataset (2).csv",
        index=False
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(app.state, "model_data", None, raising=False)
    monkeypatch.setattr(app.state, "history", [], raising=False)

    return TestClient(app)


def test_data_preview(client):
    response = client.get("/dataset/preview?n=5")

    assert response.status_code == 200
    assert len(response.json()) == 5


def test_model_train(client, sample_dataset):
    config = {
        "model_type": "logreg",
        "hyperparameters": {"max_iter": 1000}
    }

    response = client.post("/model/train", json=config)

    assert response.status_code == 200

    metrics = response.json()

    assert 0 <= metrics["accuracy"] <= 1
    assert 0 <= metrics["f1"] <= 1

    response = client.get("/model/status")

    assert response.status_code == 200

    status = response.json()

    assert status["model_status"] is True
    assert status["model_type"] == "logreg"
    assert status["hyperparameters"] == config["hyperparameters"]
    assert status["metrics"] == metrics


    data = sample_dataset.drop(columns="churn").iloc[0].to_dict()

    response = client.post("/predict", json=data)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert len(result["probabilities"]) == 2
    assert sum(result["probabilities"]) == pytest.approx(1.0)


def test_predict_without_model(client, sample_dataset):
    data = sample_dataset.drop(columns="churn").iloc[0].to_dict()

    response = client.post("/predict", json=data)

    assert response.status_code == 503
    assert response.json()["code"] == 503
    assert response.json()["details"] == "Model not loaded"