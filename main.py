import logging

from fastapi import FastAPI

from api.dataset import router as dataset_router
from api.health import router as health_router
from api.model import router as model_router
from api.predict import router as predict_router
from core.handlers import register_exception_handlers
from ml.model_storage import load_churn_model

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

app = FastAPI()

app.state.model_data = load_churn_model("models/churn_model.joblib")
app.state.history = []

app.include_router(health_router)
app.include_router(dataset_router)
app.include_router(predict_router)
app.include_router(model_router)

register_exception_handlers(app)
