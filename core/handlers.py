import logging

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from core.exceptions import DataPreparationError, ModelPredictionError
from schemas.churn import ErrorResponse

logger = logging.getLogger(__name__)


def register_exception_handlers(app: FastAPI):

    @app.exception_handler(HTTPException)
    def http_exception_handler(request, exc):

        logger.warning(
            "HTTP error. Path: %s, status: %d", request.url.path, exc.status_code
        )

        error = ErrorResponse(
            code=exc.status_code, message="HTTP error", details=exc.detail
        )

        return JSONResponse(status_code=exc.status_code, content=error.model_dump())

    @app.exception_handler(RequestValidationError)
    def request_exception_handler(request, exc):

        logger.warning("Validation error. Path: %s", request.url.path)

        error = ErrorResponse(
            code=422, message="Validation error", details=exc.errors()
        )

        return JSONResponse(status_code=422, content=error.model_dump())

    @app.exception_handler(ModelPredictionError)
    def prediction_exception_handler(request, exc):

        logger.error(
            "Prediction error. Path: %s, error: %s", request.url.path, str(exc)
        )

        error = ErrorResponse(code=500, message=str(exc), details=None)

        return JSONResponse(status_code=500, content=error.model_dump())

    @app.exception_handler(DataPreparationError)
    def preparation_exception_handler(request, exc):

        logger.error(
            "Data preparation error. Path: %s, error: %s", request.url.path, str(exc)
        )

        error = ErrorResponse(code=500, message=str(exc), details=None)

        return JSONResponse(status_code=500, content=error.model_dump())
