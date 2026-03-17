"""
Threshold rules logic for the Inference API.
"""
from .constants import Status
from ..logger.logger import get_logger

logger = get_logger("app.utils.rules")

def getStatusForReading(typeParameter: str, unit: str, value: float) -> Status:
    """
    Determines the status of a reading based on predefined thresholds.
    
    Args:
        typeParameter: The type of parameter (e.g., pressure, temperature).
        unit: The measurement unit.
        value: The numerical value of the reading.
        
    Returns:
        A Status literal indicating the severity.
    """
    key = typeParameter.strip().lower()
    unit = unit.strip().lower()
    
    logger.debug(f"Evaluating {key} value={value} {unit}")

    if key == "pressure" and unit == "bar":
        if value >= 3.5:
            return "critical"
        if value >= 2.8:
            return "warning"
        return "normal"

    if key == "temperature" and unit in {"c", "°c", "celsius"}:
        if value >= 150:
            return "critical"
        if value >= 130:
            return "warning"
        return "normal"

    if key == "gas_ppm" and unit in {"ppm", ""}:
        if value >= 20:
            return "critical"
        if value >= 5:
            return "warning"
        return "normal"

    if key == "level" and unit in {"%", "percent", "percentage"}:
        if value >= 98:
            return "critical"
        if value >= 90:
            return "warning"
        return "normal"

    return "normal"
