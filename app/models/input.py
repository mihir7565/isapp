from typing import List
from pydantic import BaseModel, Field

class InputParameter(BaseModel):
    id: str = Field(..., description="Unique identifier for this parameter reading record.")
    type_parameter: str = Field(..., description="Canonical parameter key.")
    value: float = Field(..., description="Numeric reading.")
    unit: str = Field(..., description="Unit for the numeric value.")

class InputPayload(BaseModel):
    location_id: str = Field(..., description="Unique site identifier.")
    location_name: str = Field(..., description="Human-readable site name.")
    industry_type_id: str = Field(..., description="Industry category identifier.")
    industry_type: str = Field(..., description="Industry category name.")
    company_id: str = Field(..., description="Company identifier.")
    company_name: str = Field(..., description="Human-readable company name.")
    equipment_id: str = Field(..., description="Equipment identifier.")
    equipment_type: str = Field(..., description="Equipment category/type.")
    timestamp: str = Field(..., description="ISO 8601 timestamp.")
    parameters: List[InputParameter] = Field(..., description="List of readings.")

class TrainingMetadata(BaseModel):
    location_id: str = Field(..., description="Unique site identifier.")
    location_name: str = Field(..., description="Human-readable site name.")
    industry_type_id: str = Field(..., description="Industry category identifier.")
    industry_type: str = Field(..., description="Industry category name.")
    company_id: str = Field(..., description="Company identifier.")
    company_name: str = Field(..., description="Human-readable company name.")
    equipment_id: str = Field(..., description="Equipment identifier.")
    equipment_type: str = Field(..., description="Equipment category/type.")
