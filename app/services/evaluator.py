"""
Core business logic for evaluating equipment readings in the Inference API.
"""
from typing import List
from ..models.input import InputParameter
from ..models.output import OutputResult
from ..utils.constants import severityRank, rankToStatus, messageTemplateByStatus, Status
from ..utils.rules import getStatusForReading
from ..logger.logger import get_logger

logger = get_logger("app.services.evaluator")

class EvaluatorService:
    """
    Service responsible for aggregating and evaluating multiple sensor readings.
    """
    
    def __init__(self):
        pass

    def getDisplayValue(self, value: float, unit: str) -> str:
        """
        Formats a numerical value and unit into a display-friendly string.
        """
        vStr = str(int(value)) if value.is_integer() else str(value)
        return f"{vStr} {unit}".strip().lower()

    def formatMessage(self, status: Status, equipment: str, industry: str, parameter: str, valueWithUnit: str) -> str:
        """
        Constructs a human-readable message based on the evaluation result.
        """
        template = messageTemplateByStatus.get(status, messageTemplateByStatus["normal"])
        return template.format(
            equipment=equipment.strip() or "equipment",
            industry_type=industry.strip() or "industry",
            parameter_label=parameter.strip().lower(),
            parameter_value=valueWithUnit
        )

    def evaluateReadings(self, equipmentType: str, companyName: str, parameters: List[InputParameter]) -> OutputResult:
        """
        Evaluates a list of readings and returns the consolidated status and message.
        
        Args:
            equipmentType: The type of equipment being monitored.
            companyName: The name of the monitoring company.
            parameters: A list of InputParameter objects representing the readings.
            
        Returns:
            An OutputResult object containing the overall status and summary message.
        """
        logger.debug(f"Starting evaluation for {equipmentType} with {len(parameters)} parameters")
        
        if not parameters:
            logger.warning(f"No parameters received for {equipmentType}")
            return OutputResult(
                status="normal",
                message=f"No readings received for {equipmentType}."
            )

        # Determine individual statuses and find the worst one
        maxRank = -1
        worstReading = parameters[0]
        worstStatus: Status = "normal"

        for p in parameters:
            status = getStatusForReading(p.type_parameter, p.unit, p.value)
            rank = severityRank[status]
            if rank > maxRank:
                maxRank = rank
                worstReading = p
                worstStatus = status

        overallStatus = rankToStatus[maxRank]
        displayVal = self.getDisplayValue(worstReading.value, worstReading.unit)
        
        message = self.formatMessage(
            status=worstStatus,
            equipment=equipmentType,
            industry=companyName,
            parameter=worstReading.type_parameter,
            valueWithUnit=displayVal
        )

        return OutputResult(status=overallStatus, message=message)
