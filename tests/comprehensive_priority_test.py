import sys
import os
from unittest.mock import MagicMock, patch

# Ensure app is in path
sys.path.append(os.getcwd())

from app.services.evaluator import EvaluatorService
from app.models.input import InputPayload, InputParameter

def print_scenario_header(name):
    print(f"\n{'='*20} {name} {'='*20}")

def test_permutation(service, payload, expected_status, model_type, description):
    result, mid, mtype = service.evaluate_readings(payload)
    status_match = result.status == expected_status
    model_match = mtype == model_type
    icon = "✅" if (status_match and model_match) else "❌"
    print(f"{icon} {description}")
    print(f"   Result: {result.status} ({mtype}) | Expected: {expected_status} ({model_type})")
    if not (status_match and model_match):
        sys.exit(1)

def run_comprehensive_test():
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
    print_scenario_header("EXHAUSTIVE TESTING: CASE A (Supervised Applicable)")
    
    with patch('app.services.evaluator.TrainingService.get_model') as mock_train, \
         patch('app.services.evaluator.RegressionService.evaluate_trend') as mock_reg:
        
        # Setup mock model
        mock_model = MagicMock()
        mock_train.return_value = {'model': mock_model, 'feature_names': ['p1', 'p2']}
        
        # A.1: ML Crit > Multi Crit > Rule Crit
        mock_model.predict.return_value = [1]
        mock_model.predict_proba.return_value = [[0.1, 0.9]]
        mock_reg.return_value = {"parameter_id": "p1", "is_high_risk": True, "probability": 0.95}
        base_payload.parameters[0].value = 4.0 # Rule critical
        test_permutation(service, base_payload, "critical", "supervised_time_series", "ML takes precedence over all")

        # A.2: ML Norm, Multi Crit > Rule Crit
        mock_model.predict.return_value = [0]
        mock_model.predict_proba.return_value = [[0.9, 0.1]]
        test_permutation(service, base_payload, "critical", "multivariate_time_series_analysis", "Multi-Crit takes precedence over Rule-Crit")

        # A.3: ML Norm, Multi Warn > Rule Crit
        mock_reg.return_value = {"parameter_id": "p1", "is_high_risk": False, "probability": 0.70}
        test_permutation(service, base_payload, "warning", "multivariate_time_series_analysis", "Multi-Warn takes precedence over Rule-Crit")

        # A.4: ML Norm, Multi Norm, Rule Crit
        mock_reg.return_value = None
        test_permutation(service, base_payload, "critical", "rule_based", "Rule-Crit takes precedence when others normal")

        # A.5: ML Norm, Multi Norm, Rule Warn -> Result: Normal
        base_payload.parameters[0].value = 2.9 # Rule warning
        test_permutation(service, base_payload, "normal", "rule_based", "Rule-Warn ignored in Case A (Fallback Normal)")

    # --- CASE B: Supervised NOT Applicable ---
    print_scenario_header("EXHAUSTIVE TESTING: CASE B (Supervised NOT Applicable)")
    
    with patch('app.services.evaluator.TrainingService.get_model', return_value=None), \
         patch('app.services.evaluator.RegressionService.evaluate_trend') as mock_reg:
        
        # B.1: Multi Crit > Rule Crit
        mock_reg.return_value = {"parameter_id": "p1", "is_high_risk": True, "probability": 0.95}
        base_payload.parameters[0].value = 4.0 # Rule critical
        test_permutation(service, base_payload, "critical", "multivariate_time_series_analysis", "Case B: Multi-Crit takes precedence")

        # B.2: Multi Warn > Rule Crit
        mock_reg.return_value = {"parameter_id": "p1", "is_high_risk": False, "probability": 0.70}
        test_permutation(service, base_payload, "warning", "multivariate_time_series_analysis", "Case B: Multi-Warn takes precedence over Rule-Crit")

        # B.3: Multi Norm, Rule Crit
        mock_reg.return_value = None
        base_payload.parameters[0].value = 4.0 # Rule critical
        test_permutation(service, base_payload, "critical", "rule_based", "Case B: Rule-Crit takes precedence when Multi normal")

        # B.4: Multi Norm, Rule Warn
        base_payload.parameters[0].value = 2.9 # Rule warning
        test_permutation(service, base_payload, "warning", "rule_based", "Case B: Rule-Warn active when others normal")

        # B.5: All Normal
        base_payload.parameters[0].value = 1.0 # Rule normal
        test_permutation(service, base_payload, "normal", "rule_based", "Case B: All normal correctly reported")

    print(f"\n{'='*20} ALL TESTS PASSED SUCCESSFULLY {'='*20}")

if __name__ == "__main__":
    run_comprehensive_test()
