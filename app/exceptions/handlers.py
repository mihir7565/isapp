"""
FastAPI exception handlers to unify error responses.
"""
from fastapi import Request
from fastapi.responses import JSONResponse
from .custom_exceptions import ISAAPException
from ..logger.logger import get_logger

logger = get_logger("app.exceptions")

async def isaap_exception_handler(request: Request, exc: ISAAPException):
    """Global handler for all custom ISAAPExceptions."""
    logger.error(f"Handled ISAAPException: {exc.message} (Status: {exc.status_code})")
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.__class__.__name__, "message": exc.message}
    )

async def generic_exception_handler(request: Request, exc: Exception):
    """Global fallback handler for unhandled exceptions."""
    logger.critical(f"Unhandled system error: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"error": "InternalServerError", "message": "An unexpected error occurred."}
    )
