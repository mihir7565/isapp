from pydantic import BaseModel, Field

class OutputResult(BaseModel):
    status: str = Field(..., description="Summary status: normal, warning, or critical.")
    message: str = Field(..., description="Analysis message.")

class OutputPayload(BaseModel):
    location_id: str = Field(..., description="Unique identifier for the site.")
    industry_type_id: str = Field(..., description="Industry identifier.")
    company_id: str = Field(..., description="Organization ID.")
    equipment_id: str = Field(..., description="Asset number.")
    model_id: str = Field(..., description="Equipment version.")
    model_type: str = Field(..., description="Analysis algorithm identifier.")
    timestamp: str = Field(..., description="ISO 8601 timestamp.")
    result: OutputResult = Field(..., description="Analysis result.")

class TrainingResponse(BaseModel):
    message: str = Field(..., description="Status message of the training request.")
    model_id: str = Field("supervised_001", description="Model identifier.")
    status: str = Field("accepted", description="Request status.")
