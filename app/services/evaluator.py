"""
Core business logic for evaluating equipment readings in the Inference API.
"""
from typing import List
from ..models.input import InputParameter, InputPayload
from ..models.output import OutputResult
from ..utils.constants import severityRank, rankToStatus, messageTemplateByStatus, Status
from ..utils.rules import get_status_for_reading
from .regression_service import RegressionService
from .training_service import TrainingService
from ..logger.logger import get_logger

logger = get_logger("app.services.evaluator")

class EvaluatorService:
    """
    Service responsible for aggregating and evaluating multiple sensor readings.
    """
    
    def __init__(self):
        self.regression_service = RegressionService()
        self.training_service = TrainingService()

    def get_display_value(self, value: float, unit: str) -> str:
        """
        Formats a numerical value and unit into a display-friendly string.
        """
        v_str = str(int(value)) if value.is_integer() else str(value)
        return f"{v_str} {unit}".strip().lower()

    def format_message(self, status: Status, equipment: str, industry: str, parameter: str, value_with_unit: str) -> str:
        """
        Constructs a human-readable message based on the evaluation result.
        """
        template = messageTemplateByStatus.get(status, messageTemplateByStatus["normal"])
        return template.format(
            equipment=equipment.strip() or "equipment",
            industry_type=industry.strip() or "industry",
            parameter_label=parameter.strip().lower(),
            parameter_value=value_with_unit
        )

    def evaluate_readings(self, payload: InputPayload) -> tuple[OutputResult, str, str]:
        """
        Evaluates a list of readings and returns the consolidated status and message.
        
        Priority:
        Case A: Supervised Model Applicable (Exists + Matches Schema)
          1. Supervised Model (if predicts failure)
          2. Multivariate Analysis (Regression hits)
          3. Rule-based Critical
          4. Fallback: Normal
          
        Case B: Supervised Model NOT Applicable
          1. Rule-based Critical
          2. Multivariate Analysis (Regression hits)
          3. Fallback: Normal
        """
        equipment_type = payload.equipment_type
        company_name = payload.company_name
        parameters = payload.parameters

        logger.debug(f"Starting evaluation for {equipment_type} with {len(parameters)} parameters")
        
        if not parameters:
            logger.warning(f"No parameters received for {equipment_type}")
            return OutputResult(
                status="normal",
                message=f"No readings received for {equipment_type}."
            )

        # Pre-calculate Rule-based and Multivariate results to use in both cases
        
        # Rule-based Check
        max_rank = -1
        worst_reading = parameters[0]
        worst_status: Status = "normal"
        for p in parameters:
            status = get_status_for_reading(p.type_parameter, p.unit, p.value)
            rank = severityRank[status]
            if rank > max_rank:
                max_rank = rank
                worst_reading = p
                worst_status = status
        overall_rule_status = rankToStatus[max_rank]

        # Multivariate (Regression) Check
        regression_hits = []
        for p in parameters:
            res = self.regression_service.evaluate_trend(
                company_id=payload.company_id,
                location_id=payload.location_id,
                equipment_id=payload.equipment_id,
                parameter_id=p.id,
                type_parameter=p.type_parameter,
                unit=p.unit
            )
            if res:
                regression_hits.append(res)
        
        # Supervised Model Check
        model_info = self.training_service.get_model(payload.location_id, payload.company_id, payload.equipment_id)
        is_supervised_applicable = False
        if model_info:
            feature_names = model_info['feature_names']
            payload_feature_ids = sorted([p.id for p in payload.parameters])
            expected_feature_ids = sorted(feature_names)
            if payload_feature_ids == expected_feature_ids:
                is_supervised_applicable = True

        # --- CASE A: Supervised Applicable ---
        if is_supervised_applicable:
            # 1. Supervised
            model = model_info['model']
            feature_names = model_info['feature_names']
            param_map = {p.id: p.value for p in payload.parameters}
            try:
                X = [param_map[fname] for fname in feature_names]
                prediction = model.predict([X])[0]
                proba = model.predict_proba([X])[0][1]
                
                if prediction == 1 or proba > 0.5:
                    status = "critical"
                    sensors_str = ", ".join([f"{p.type_parameter} ({p.id})" for p in payload.parameters])
                    message = f"Supervised model predicts failure point reached. Active sensors: {sensors_str}. Probability: {proba:.2f}. Issue likely soon."
                    return OutputResult(status=status, message=message), "supervised_001", "supervised_time_series"
            except Exception as e:
                logger.error(f"Supervised inference error: {e}")

            # 2. Multivariate Critical (High Risk)
            multi_crit = next((h for h in regression_hits if h.get("is_high_risk", False)), None)
            if multi_crit:
                prob = multi_crit.get("probability", 0.0)
                trigger_param = next(p for p in parameters if p.id == multi_crit["parameter_id"])
                display_val = self.get_display_value(trigger_param.value, trigger_param.unit) 
                message = f"High-risk trend detected (probability: {prob:.2f}). In 30 mins the {multi_crit['parameter_id']} reading will go critical. Current: {display_val}."
                return OutputResult(status="critical", message=message), "model_002", "multivariate_time_series_analysis"

            # 3. Multivariate Warning (Not High Risk)
            if regression_hits:
                hit = regression_hits[0]
                trigger_param = next(p for p in parameters if p.id == hit["parameter_id"])
                display_val = self.get_display_value(trigger_param.value, trigger_param.unit) 
                message = self.format_message(
                    status="regression_critical",
                    equipment=equipment_type,
                    industry=company_name,
                    parameter=hit["parameter_id"],
                    value_with_unit=display_val
                )
                return OutputResult(status="warning", message=message), "model_002", "multivariate_time_series_analysis"

            # 4. Rule-based Critical
            if overall_rule_status == "critical":
                display_val = self.get_display_value(worst_reading.value, worst_reading.unit)
                message = self.format_message(
                    status="critical",
                    equipment=equipment_type,
                    industry=company_name,
                    parameter=worst_reading.type_parameter,
                    value_with_unit=display_val
                )
                return OutputResult(status="critical", message=message), "model_001", "rule_based"

        # --- CASE B: Supervised NOT Applicable (or Supervised returned Normal) ---
        else:
            # 1. Multivariate Critical (High Risk)
            multi_crit = next((h for h in regression_hits if h.get("is_high_risk", False)), None)
            if multi_crit:
                prob = multi_crit.get("probability", 0.0)
                trigger_param = next(p for p in parameters if p.id == multi_crit["parameter_id"])
                display_val = self.get_display_value(trigger_param.value, trigger_param.unit) 
                message = f"High-risk trend detected (probability: {prob:.2f}). In 30 mins the {multi_crit['parameter_id']} reading will go critical. Current: {display_val}."
                return OutputResult(status="critical", message=message), "model_002", "multivariate_time_series_analysis"

            # 2. Multivariate Warning (Not High Risk)
            if regression_hits:
                hit = regression_hits[0] # Use first trend if multiple
                trigger_param = next(p for p in parameters if p.id == hit["parameter_id"])
                display_val = self.get_display_value(trigger_param.value, trigger_param.unit) 
                message = self.format_message(
                    status="regression_critical",
                    equipment=equipment_type,
                    industry=company_name,
                    parameter=hit["parameter_id"],
                    value_with_unit=display_val
                )
                return OutputResult(status="warning", message=message), "model_002", "multivariate_time_series_analysis"

            # 3. Rule-based Critical
            if overall_rule_status == "critical":
                display_val = self.get_display_value(worst_reading.value, worst_reading.unit)
                message = self.format_message(
                    status="critical",
                    equipment=equipment_type,
                    industry=company_name,
                    parameter=worst_reading.type_parameter,
                    value_with_unit=display_val
                )
                return OutputResult(status="critical", message=message), "model_001", "rule_based"

            # 4. Rule-based Warning
            if overall_rule_status == "warning":
                display_val = self.get_display_value(worst_reading.value, worst_reading.unit)
                message = self.format_message(
                    status="warning",
                    equipment=equipment_type,
                    industry=company_name,
                    parameter=worst_reading.type_parameter,
                    value_with_unit=display_val
                )
                return OutputResult(status="warning", message=message), "model_001", "rule_based"

        # --- FALLBACK ---
        display_val = self.get_display_value(parameters[0].value, parameters[0].unit)
        message = self.format_message(
            status="normal",
            equipment=equipment_type,
            industry=company_name,
            parameter=parameters[0].type_parameter,
            value_with_unit=display_val
        )
        return OutputResult(status="normal", message=message), "model_001", "rule_based"
