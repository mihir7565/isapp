"""
Entry point for the Inference API service.
"""
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from .models.input import InputPayload
from .models.output import OutputPayload
from .services.evaluator import EvaluatorService
from .logger.logger import get_logger

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for the FastAPI application.
    Handles startup and shutdown logic.
    """
    # Startup logic can be added here
    logger.info("Inference API starting up...")
    yield
    # Shutdown logic can be added here
    logger.info("Inference API shutting down...")

app = FastAPI(title="Inference API", version="1.1.0", lifespan=lifespan)
evaluator = EvaluatorService()
logger = get_logger("app.api")

@app.get("/health_check", tags=["Health Check"])
async def health_check():
    """
    Health check endpoint to verify service availability.
    """
    return JSONResponse(content={"status": "ok"}, media_type="application/json")

@app.post("/isaap/infer", response_model=OutputPayload)
def infer_anomalous_value(payload: InputPayload) -> OutputPayload:
    """
    Processes equipment readings and returns a consolidated status prediction.
    """
    logger.info(f"Received status request for location={payload.location_id}, equipment={payload.equipment_id}")
    
    result = evaluator.evaluateReadings(
        equipmentType=payload.equipment_type,
        companyName=payload.company_name,
        parameters=payload.parameters
    )

    logger.info(f"Returning evaluation result: status={result.status}")

    return OutputPayload(
        location_id=payload.location_id,
        industry_type_id=payload.industry_type_id,
        company_id=payload.company_id,
        equipment_id=payload.equipment_id,
        model_id="mod_001",
        model_type="prophet",
        timestamp=payload.timestamp,
        result=result
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
