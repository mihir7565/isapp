import unittest
from unittest.mock import MagicMock, patch
from app.services.evaluator import EvaluatorService
from app.models.input import InputPayload, InputParameter

class TestPriorityLogic(unittest.TestCase):
    def setUp(self):
        self.service = EvaluatorService()
        self.payload = InputPayload(
            location_id="loc_1",
            location_name="Loc 1",
            industry_type_id="ind_1",
            industry_type="steel",
            company_id="cmp_1",
            company_name="Cmp 1",
            equipment_id="eq_1",
            equipment_type="reactor",
            timestamp="2026-03-18T00:00:00Z",
            parameters=[
                InputParameter(id="p1", type_parameter="pressure", value=1.0, unit="bar"),
                InputParameter(id="p2", type_parameter="temperature", value=100.0, unit="c")
            ]
        )

    @patch('app.services.evaluator.TrainingService.get_model')
    @patch('app.services.evaluator.RegressionService.evaluate_trend')
    def test_rule_based_warning_ignored(self, mock_regression, mock_training):
        # Setup: Rules would return warning (pressure=2.9), no supervised, no regression
        self.payload.parameters[0].value = 2.9
        mock_training.return_value = None
        mock_regression.return_value = None
        
        result, model_id, model_type = self.service.evaluate_readings(self.payload)
        
        self.assertEqual(result.status, "normal") # Warning should be ignored
        self.assertEqual(model_type, "rule_based")

    @patch('app.services.evaluator.TrainingService.get_model')
    @patch('app.services.evaluator.RegressionService.evaluate_trend')
    def test_rule_based_critical_kept(self, mock_regression, mock_training):
        # Setup: Rules would return critical (pressure=4.0), no supervised, no regression
        self.payload.parameters[0].value = 4.0
        mock_training.return_value = None
        mock_regression.return_value = None
        
        result, model_id, model_type = self.service.evaluate_readings(self.payload)
        
        self.assertEqual(result.status, "critical")
        self.assertEqual(model_type, "rule_based")

    @patch('app.services.evaluator.TrainingService.get_model')
    @patch('app.services.evaluator.RegressionService.evaluate_trend')
    def test_supervised_priority(self, mock_regression, mock_training):
        # Setup: Supervised predicts failure (1), Regression exists, Rules critical
        self.payload.parameters[0].value = 4.0 # Rules critical
        
        mock_model = MagicMock()
        mock_model.predict.return_value = [1]
        mock_model.predict_proba.return_value = [[0.1, 0.9]]
        mock_training.return_value = {
            'model': mock_model,
            'feature_names': ['p1', "p2"]
        }
        
        mock_regression.return_value = {"parameter_id": "p1"} # Multivariate hit
        
        result, model_id, model_type = self.service.evaluate_readings(self.payload)
        
        # Supervised should win
        self.assertEqual(result.status, "critical")
        self.assertEqual(model_type, "supervised_time_series")
        self.assertIn("Supervised model predicts failure", result.message)

    @patch('app.services.evaluator.TrainingService.get_model')
    @patch('app.services.evaluator.RegressionService.evaluate_trend')
    def test_supervised_schema_mismatch(self, mock_regression, mock_training):
        # Setup: Supervised model exists but expects 'p3', payload has 'p1', 'p2'
        mock_training.return_value = {
            'model': MagicMock(),
            'feature_names': ['p3']
        }
        mock_regression.return_value = None
        self.payload.parameters[0].value = 4.0 # Rules critical
        
        result, model_id, model_type = self.service.evaluate_readings(self.payload)
        
        # Should skip supervised and fall back to Rules critical
        self.assertEqual(model_type, "rule_based")
        self.assertEqual(result.status, "critical")

    @patch('app.services.evaluator.TrainingService.get_model')
    @patch('app.services.evaluator.RegressionService.evaluate_trend')
    def test_multivariate_priority_over_rules(self, mock_regression, mock_training):
        # Setup: No supervised, Regression hits, Rules critical
        mock_training.return_value = None
        mock_regression.return_value = {"parameter_id": "p1"}
        self.payload.parameters[0].value = 4.0 # Rules critical
        
        result, model_id, model_type = self.service.evaluate_readings(self.payload)
        
        # Multivariate should win over Rules? 
        # Wait, if Rules are CRITICAL, maybe they should win? 
        # The user said "if superivsed give it the highest value and then multivariate analysis".
        # This implies Supervised > Multivariate > Rules.
        self.assertEqual(model_type, "multivariate_time_series_analysis")
        self.assertEqual(result.status, "warning") # Regression returns warning

if __name__ == '__main__':
    unittest.main()
