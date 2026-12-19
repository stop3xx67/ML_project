from fastapi import APIRouter, HTTPException, Request

from ml.dataset import get_dataset

router = APIRouter()


@router.get("/")
def first_task():
    return {"message": "ml churn service is running"}


@router.get("/health")
def health_status(request: Request):
    model_loaded = request.app.state.model_data is not None

    try:
        get_dataset()
        dataset_loaded = True
    except HTTPException:
        dataset_loaded = False

    return {
        "status": "ok" if model_loaded and dataset_loaded else "degraded",
        "model_loaded": model_loaded,
        "dataset_loaded": dataset_loaded,
    }
