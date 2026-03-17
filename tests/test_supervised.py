import httpx
import time
import pandas as pd
import io
import os

BASE_URL = "http://localhost:8000"

def test_supervised_flow():
    # 1. Generate Training Data
    # 100 rows, 4 sensors, random binary labels
    data = {
        'label': [0] * 50 + [1] * 50,
        'sensor_1': [10.0 + i for i in range(50)] + [100.0 + i for i in range(50)],
        'sensor_2': [20.0 + i for i in range(50)] + [200.0 + i for i in range(50)],
        'sensor_3': [30.0 + i for i in range(50)] + [300.0 + i for i in range(50)],
        'sensor_4': [40.0 + i for i in range(50)] + [400.0 + i for i in range(50)],
    }
    df = pd.DataFrame(data)
    csv_buffer = io.BytesIO()
    df.to_csv(csv_buffer, index=False)
    csv_buffer.seek(0)

    metadata = {
        "location_id": "loc_001",
        "location_name": "Test Site",
        "industry_type_id": "ind_001",
        "industry_type": "Manufacturing",
        "company_id": "comp_001",
        "company_name": "Test Co",
        "equipment_id": "equip_001",
        "equipment_type": "Supervised Motor"
    }

    # 2. Upload and Train
    print("Uploading training data...")
    with httpx.Client() as client:
        files = {"file": ("training.csv", csv_buffer, "text/csv")}
        response = client.post(f"{BASE_URL}/isaap/train", data=metadata, files=files)
        print(f"Train response: {response.json()}")
        assert response.status_code == 200

    # Wait for background task
    print("Waiting for training to complete...")
    time.sleep(5)

    # 3. Test Inference (Normal Case)
    print("Testing Normal Inference...")
    infer_payload = {
        "location_id": "loc_001",
        "location_name": "Test Site",
        "industry_type_id": "ind_001",
        "industry_type": "Manufacturing",
        "company_id": "comp_001",
        "company_name": "Test Co",
        "equipment_id": "equip_001",
        "equipment_type": "Supervised Motor",
        "timestamp": "2026-03-18T00:00:00Z",
        "parameters": [
            {"id": "sensor_1", "type_parameter": "temp", "value": 15.0, "unit": "c"},
            {"id": "sensor_2", "type_parameter": "press", "value": 25.0, "unit": "bar"},
            {"id": "sensor_3", "type_parameter": "vib", "value": 35.0, "unit": "mm/s"},
            {"id": "sensor_4", "type_parameter": "gas", "value": 45.0, "unit": "ppm"},
        ]
    }
    
    with httpx.Client() as client:
        response = client.post(f"{BASE_URL}/isaap/infer", json=infer_payload)
        res_json = response.json()
        print(f"Normal Inference response: {res_json}")
        assert res_json["model_id"] == "supervised_001"
        assert res_json["result"]["status"] == "normal"

    # 4. Test Inference (Critical Case)
    print("Testing Critical Inference...")
    infer_payload["parameters"] = [
        {"id": "sensor_1", "type_parameter": "temp", "value": 150.0, "unit": "c"},
        {"id": "sensor_2", "type_parameter": "press", "value": 250.0, "unit": "bar"},
        {"id": "sensor_3", "type_parameter": "vib", "value": 350.0, "unit": "mm/s"},
        {"id": "sensor_4", "type_parameter": "gas", "value": 450.0, "unit": "ppm"},
    ]

    with httpx.Client() as client:
        response = client.post(f"{BASE_URL}/isaap/infer", json=infer_payload)
        res_json = response.json()
        print(f"Critical Inference response: {res_json}")
        assert res_json["model_id"] == "supervised_001"
        assert res_json["result"]["status"] == "critical"
        assert "Supervised model predicts failure" in res_json["result"]["message"]

    # 5. Test Prioritization (Rule-based Critical)
    print("Testing Prioritization...")
    # Add a parameter that hits a rule-based critical (e.g., temperature > 200)
    # Note: getStatusForReading rules are in app/utils/rules.py
    # I'll check a known critical threshold.
    infer_payload["parameters"].append({"id": "rule_crit", "type_parameter": "temperature", "value": 500.0, "unit": "c"})
    
    with httpx.Client() as client:
        response = client.post(f"{BASE_URL}/isaap/infer", json=infer_payload)
        res_json = response.json()
        print(f"Prioritized response: {res_json}")
        assert res_json["model_id"] == "model_001"
        assert res_json["result"]["status"] == "critical"
        assert "temperature" in res_json["result"]["message"]

    print("ALL SUPERVISED TESTS PASSED!")

if __name__ == "__main__":
    # Start server in background if not already running? 
    # For now, I'll assume I'll start it manually or via run_command.
    test_supervised_flow()
