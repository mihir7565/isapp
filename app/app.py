"""
Entry point for the Inference API service.
"""
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Depends, Form, BackgroundTasks
from fastapi.responses import JSONResponse

from .models.input import InputPayload, TrainingMetadata
from .models.output import OutputPayload, TrainingResponse
from .services.evaluator import EvaluatorService
from .services.training_service import TrainingService
from .logger.logger import get_logger
from .utils.csv_logger import log_reading
from .exceptions.custom_exceptions import ISAAPException
from .exceptions.handlers import isaap_exception_handler, generic_exception_handler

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
app.add_exception_handler(ISAAPException, isaap_exception_handler)
app.add_exception_handler(Exception, generic_exception_handler)

evaluator = EvaluatorService()
training_service = TrainingService()
logger = get_logger("app.api")

def get_training_metadata(
    location_id: str = Form(...),
    location_name: str = Form(...),
    industry_type_id: str = Form(...),
    industry_type: str = Form(...),
    company_id: str = Form(...),
    company_name: str = Form(...),
    equipment_id: str = Form(...),
    equipment_type: str = Form(...)
) -> TrainingMetadata:
    return TrainingMetadata(
        location_id=location_id,
        location_name=location_name,
        industry_type_id=industry_type_id,
        industry_type=industry_type,
        company_id=company_id,
        company_name=company_name,
        equipment_id=equipment_id,
        equipment_type=equipment_type
    )

@app.get("/health_check", tags=["Health Check"])
async def health_check():
    """
    Health check endpoint to verify service availability.
    """
    return JSONResponse(content={"status": "ok"}, media_type="application/json")

@app.post("/isaap/train", response_model=TrainingResponse)
async def train_model(
    background_tasks: BackgroundTasks,
    metadata: TrainingMetadata = Depends(get_training_metadata),
    file: UploadFile = File(...)
):
    """
    Endpoint to upload training data and trigger model training.
    """
    logger.info(f"Received training request for equipment={metadata.equipment_id}")
    
    # Validate file type
    if not file.filename.endswith('.csv'):
        return JSONResponse(content={"error": "Only CSV files are allowed."}, status_code=400)
    
    try:
        # Save training data
        training_service.process_and_save_data(
            file.file, 
            metadata.location_id, 
            metadata.company_id, 
            metadata.equipment_id
        )
        
        # Trigger training in background
        background_tasks.add_task(
            training_service.train_model, 
            metadata.location_id, 
            metadata.company_id, 
            metadata.equipment_id
        )
        
        return TrainingResponse(
            message="Training data received. Model training started in background.",
            model_id="supervised_001",
            status="accepted"
        )
    except Exception as e:
        logger.error(f"Training failed: {e}")
        return JSONResponse(content={"error": str(e)}, status_code=400)

@app.post("/isaap/infer", response_model=OutputPayload)
def infer_anomalous_value(payload: InputPayload) -> OutputPayload:
    """
    Processes equipment readings and returns a consolidated status prediction.
    """
    logger.info(f"Received status request for location={payload.location_id}, equipment={payload.equipment_id}")
    
    # Log reading to CSV
    try:
        log_reading(payload)
    except Exception as e:
        logger.error(f"Failed to log reading to CSV: {str(e)}")

    result, model_id, model_type = evaluator.evaluate_readings(payload)

    logger.info(f"Returning evaluation result: status={result.status}, model={model_id}")

    return OutputPayload(
        location_id=payload.location_id,
        industry_type_id=payload.industry_type_id,
        company_id=payload.company_id,
        equipment_id=payload.equipment_id,
        model_id=model_id,
        model_type=model_type,
        timestamp=payload.timestamp,
        result=result
    )

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
