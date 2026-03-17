"""
Threshold rules logic for the Inference API.
"""
from .constants import Status
from ..logger.logger import get_logger

logger = get_logger("app.utils.rules")

def get_status_for_reading(type_parameter: str, unit: str, value: float) -> Status:
    """
    Determines the status of a reading based on predefined thresholds.
    """
    key = type_parameter.strip().lower()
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

def get_critical_threshold(type_parameter: str, unit: str) -> float:
    """
    Returns the critical threshold for a given parameter type and unit.
    """
    key = type_parameter.strip().lower()
    unit = unit.strip().lower()
    
    if key == "pressure" and unit == "bar":
        return 3.5
    if key == "temperature" and unit in {"c", "°c", "celsius"}:
        return 150.0
    if key == "gas_ppm" and unit in {"ppm", ""}:
        return 20.0
    if key == "level" and unit in {"%", "percent", "percentage"}:
        return 98.0
        
    return float('inf')
