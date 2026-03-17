import json
import unittest
from fastapi.testclient import TestClient
from app.app import app

client = TestClient(app)

class TestISAAPAPI(unittest.TestCase):
    def setUp(self):
        self.base_payload = {
            "location_id": "loc_001",
            "location_name": "Test Site",
            "industry_type_id": "ind_001",
            "industry_type": "steel",
            "company_id": "cmp_001",
            "company_name": "Test Co",
            "equipment_id": "eq_001",
            "equipment_type": "reactor",
            "timestamp": "2026-03-17T23:00:00Z",
            "parameters": []
        }

    def _post(self, parameters):
        payload = self.base_payload.copy()
        payload["parameters"] = parameters
        return client.post("/isaap/infer", json=payload)

    def test_01_all_normal(self):
        params = [
            {"id": "p1", "type_parameter": "pressure", "value": 1.0, "unit": "bar"},
            {"id": "p2", "type_parameter": "temperature", "value": 100.0, "unit": "c"}
        ]
        response = self._post(params)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["status"], "normal")

    def test_02_single_warning(self):
        params = [
            {"id": "p1", "type_parameter": "pressure", "value": 2.9, "unit": "bar"},
            {"id": "p2", "type_parameter": "temperature", "value": 100.0, "unit": "c"}
        ]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "warning")

    def test_03_single_critical(self):
        params = [
            {"id": "p1", "type_parameter": "pressure", "value": 1.0, "unit": "bar"},
            {"id": "p2", "type_parameter": "temperature", "value": 155.0, "unit": "c"}
        ]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "critical")

    def test_04_critical_trumps_warning(self):
        params = [
            {"id": "p1", "type_parameter": "pressure", "value": 2.9, "unit": "bar"}, # Warning
            {"id": "p2", "type_parameter": "temperature", "value": 155.0, "unit": "c"} # Critical
        ]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "critical")
        self.assertIn("critical", response.json()["result"]["message"].lower())

    def test_05_multiple_criticals(self):
        params = [
            {"id": "p1", "type_parameter": "pressure", "value": 4.0, "unit": "bar"}, # Critical
            {"id": "p2", "type_parameter": "temperature", "value": 160.0, "unit": "c"} # Critical
        ]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "critical")

    def test_06_pressure_boundary_warning(self):
        params = [{"id": "p1", "type_parameter": "pressure", "value": 2.8, "unit": "bar"}]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "warning")

    def test_07_pressure_boundary_critical(self):
        params = [{"id": "p1", "type_parameter": "pressure", "value": 3.5, "unit": "bar"}]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "critical")

    def test_08_gas_ppm_warning(self):
        params = [{"id": "p1", "type_parameter": "gas_ppm", "value": 10.0, "unit": "ppm"}]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "warning")

    def test_09_gas_ppm_critical(self):
        params = [{"id": "p1", "type_parameter": "gas_ppm", "value": 25.0, "unit": "ppm"}]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "critical")

    def test_10_level_boundary_critical(self):
        params = [{"id": "p1", "type_parameter": "level", "value": 98.0, "unit": "%"}]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "critical")

    def test_11_empty_parameters(self):
        response = self._post([])
        self.assertEqual(response.json()["result"]["status"], "normal")
        self.assertIn("No readings received", response.json()["result"]["message"])

    def test_12_temperature_boundary_warning(self):
        params = [{"id": "p1", "type_parameter": "temperature", "value": 130.0, "unit": "c"}]
        response = self._post(params)
        self.assertEqual(response.json()["result"]["status"], "warning")

if __name__ == "__main__":
    unittest.main()
