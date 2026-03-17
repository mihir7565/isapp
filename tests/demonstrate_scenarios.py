import sys
import os
from unittest.mock import MagicMock, patch

# Ensure app is in path
sys.path.append(os.getcwd())

from app.services.evaluator import EvaluatorService
from app.models.input import InputPayload, InputParameter

def print_scenario_header(name):
    print(f"\n{'='*20} {name} {'='*20}")

def demonstrate():
    service = EvaluatorService()
    
    # Base payload
    base_payload = InputPayload(
        location_id="loc_demo",
        location_name="Demo Site",
        industry_type_id="ind_demo",
        industry_type="steel",
        company_id="cmp_demo",
        company_name="Demo Co",
        equipment_id="eq_demo",
        equipment_type="reactor",
        timestamp="2026-03-18T00:00:00Z",
        parameters=[
            InputParameter(id="p1", type_parameter="pressure", value=1.0, unit="bar"),
            InputParameter(id="p2", type_parameter="temperature", value=100.0, unit="c")
        ]
    )

    # --- CASE A: Supervised Applicable ---
    print_scenario_header("CASE A: Supervised Applicable")
    
    with patch('app.services.evaluator.TrainingService.get_model') as mock_train, \
         patch('app.services.evaluator.RegressionService.evaluate_trend') as mock_reg:
        
        # Setup mock model
        mock_model = MagicMock()
        mock_train.return_value = {'model': mock_model, 'feature_names': ['p1', 'p2']}
        
        # Test A.1: Supervised predicts Critical (Priority 1)
        mock_model.predict.return_value = [1]
        mock_model.predict_proba.return_value = [[0.1, 0.9]]
        mock_reg.return_value = {"parameter_id": "p1"} # Multivariate hit
        base_payload.parameters[0].value = 4.0 # Rule critical
        
        result, mid, mtype = service.evaluate_readings(base_payload)
        print(f"[TEST A.1] ML Critical + Multivariate + Rule Critical: Result -> {result.status} (Model: {mtype})")

        # Test A.2: Supervised Normal, Multivariate Warning (Priority 2)
        mock_model.predict.return_value = [0]
        mock_model.predict_proba.return_value = [[0.9, 0.1]]
        mock_reg.return_value = {"parameter_id": "p1"} # Multivariate hit
        base_payload.parameters[0].value = 4.0 # Rule critical
        
        result, mid, mtype = service.evaluate_readings(base_payload)
        print(f"[TEST A.2] ML Normal + Multivariate + Rule Critical: Result -> {result.status} (Model: {mtype})")

        # Test A.3: Supervised Normal, Multivariate Normal, Rule Critical (Priority 3)
        mock_reg.return_value = None
        base_payload.parameters[0].value = 4.0 # Rule critical
        
        result, mid, mtype = service.evaluate_readings(base_payload)
        print(f"[TEST A.3] ML Normal + Multivariate Normal + Rule Critical: Result -> {result.status} (Model: {mtype})")

    # --- CASE B: Revised 4-Level Priority ---
    print_scenario_header("CASE B: Revised 4-Level Priority")
    
    with patch('app.services.evaluator.TrainingService.get_model', return_value=None), \
         patch('app.services.evaluator.RegressionService.evaluate_trend') as mock_reg:
        
        # Test B.1: Multivariate Critical (Priority 1)
        mock_reg.return_value = {"parameter_id": "p1", "is_high_risk": True, "probability": 0.95}
        base_payload.parameters[0].value = 4.0 # Rule critical
        
        result, mid, mtype = service.evaluate_readings(base_payload)
        print(f"[TEST B.1] Multi-Crit + Rule-Crit: Result -> {result.status} (Expected: critical, Model: {mtype})")

        # Test B.2: Multivariate Warning (Priority 2)
        mock_reg.return_value = {"parameter_id": "p1", "is_high_risk": False, "probability": 0.70}
        base_payload.parameters[0].value = 4.0 # Rule critical
        
        result, mid, mtype = service.evaluate_readings(base_payload)
        print(f"[TEST B.2] Multi-Warn + Rule-Crit: Result -> {result.status} (Expected: warning, Model: {mtype})")

        # Test B.3: Rule-based Critical (Priority 3)
        mock_reg.return_value = None
        base_payload.parameters[0].value = 4.0 # Rule critical
        
        result, mid, mtype = service.evaluate_readings(base_payload)
        print(f"[TEST B.3] No Multi + Rule-Crit: Result -> {result.status} (Expected: critical, Model: {mtype})")

        # Test B.4: Rule-based Warning (Priority 4)
        mock_reg.return_value = None
        base_payload.parameters[0].value = 2.9 # Rule warning
        
        result, mid, mtype = service.evaluate_readings(base_payload)
        print(f"[TEST B.4] No Multi + Rule-Warn: Result -> {result.status} (Expected: warning, Model: {mtype})")

if __name__ == "__main__":
    demonstrate()
