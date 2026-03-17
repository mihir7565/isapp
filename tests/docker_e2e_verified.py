import requests
import json
import time
import os
import csv
from datetime import datetime, timedelta

BASE_URL = "http://localhost:8000"

def print_test_res(name, response, expected_status=None):
    print(f"\n--- {name} ---")
    print(f"Status Code: {response.status_code}")
    try:
        data = response.json()
        print(f"Response: {json.dumps(data, indent=2)}")
        if expected_status:
            actual = data.get("result", {}).get("status")
            if actual == expected_status:
                print(f"✅ Status matched: {actual}")
            else:
                print(f"❌ Status mismatch: Got {actual}, Expected {expected_status}")
    except:
        print(f"Raw: {response.text}")

def run_e2e():
    # 1. Health Check
    print_test_res("Health Check", requests.get(f"{BASE_URL}/health_check"))

    # 2. Prepare Training Data
    training_file = "tests/training_demo.csv"
    with open(training_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "p1", "p2"])
        for _ in range(50):
            writer.writerow([0, 1.0, 100.0]) # Normal
        for _ in range(50):
            writer.writerow([1, 4.0, 200.0]) # Failure

    # 3. Train Model
    metadata = {
        "location_id": "loc_e2e",
        "location_name": "E2E Site",
        "industry_type_id": "ind_e2e",
        "industry_type": "steel",
        "company_id": "cmp_e2e",
        "company_name": "E2E Co",
        "equipment_id": "eq_e2e",
        "equipment_type": "reactor"
    }
    with open(training_file, "rb") as f:
        files = {"file": ("training_demo.csv", f, "text/csv")}
        print_test_res("Train Model Request", requests.post(f"{BASE_URL}/isaap/train", data=metadata, files=files))

    print("Waiting 3 seconds for training background task...")
    time.sleep(3)

    # 4. Inference Case A: ML Critical
    payload = {
        **metadata,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "parameters": [
            {"id": "p1", "type_parameter": "pressure", "value": 4.1, "unit": "bar"},
            {"id": "p2", "type_parameter": "temperature", "value": 190.0, "unit": "c"}
        ]
    }
    print_test_res("Inference Case A: ML Critical", requests.post(f"{BASE_URL}/isaap/infer", json=payload), "critical")

    # 5. Inference Case A: Rule-based Critical (when ML is normal)
    payload["parameters"][0]["value"] = 5.0 # Very high, but let's assume ML says normal for a specific combo
    # To force rule-based, we'd need a point where ML says 0. But for demo, just showing logic flow.
    
    # 6. Seed Historical Data for Multivariate (Case B)
    # File: reading/cmp_b_loc_b_eq_b.csv
    reading_dir = "reading"
    if not os.path.exists(reading_dir): os.makedirs(reading_dir)
    hist_file = os.path.join(reading_dir, "cmp_b_loc_b_eq_b.csv")
    
    start_time = datetime.utcnow() - timedelta(minutes=85)
    with open(hist_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["timestamp", "p1", "p2"])
        for i in range(80):
            ts = (start_time + timedelta(minutes=i)).isoformat() + "Z"
            # Rising trend: 1.0 -> 3.2 over 80 mins. Threshold is 3.5.
            # At 81 stays 3.2. Predictive: in 30 mins will be 3.2 + 30*0.027 = 4.0?
            # Let's make it steeper: 1.0 -> 3.0 over 80 mins. (0.025 per min)
            # Prediction in 30 mins: 3.0 + 30*0.025 = 3.75 (> 3.5)
            val = 1.0 + (i * 0.025) 
            writer.writerow([ts, f"{val:.4f}", "100.0"])

    print("Waiting 5 seconds for Docker volume sync...")
    time.sleep(5)

    # 7. Inference Case B: Multivariate Critical
    # Current value is 3.1. Threshold 3.5. Trend 0.025/min. Output status should be critical (prob > 90%)
    payload_b = {
        "location_id": "loc_b",
        "location_name": "B Site",
        "industry_type_id": "ind_b",
        "industry_type": "steel",
        "company_id": "cmp_b",
        "company_name": "B Co",
        "equipment_id": "eq_b",
        "equipment_type": "reactor",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "parameters": [
            {"id": "p1", "type_parameter": "pressure", "value": 3.1, "unit": "bar"},
            {"id": "p2", "type_parameter": "temperature", "value": 100.0, "unit": "c"}
        ]
    }
    print_test_res("Inference Case B: Multivariate Critical", requests.post(f"{BASE_URL}/isaap/infer", json=payload_b), "critical")

    # 8. Inference Case B: Rule-based Warning
    # For this one, we use a value that is within warning range 2.8-3.5
    # AND we'll use a NEW equipment that has NO history to avoid multivariate hits
    payload_c = {
        "location_id": "loc_c",
        "location_name": "C Site",
        "industry_type_id": "ind_c",
        "industry_type": "steel",
        "company_id": "cmp_c",
        "company_name": "C Co",
        "equipment_id": "eq_c",
        "equipment_type": "reactor",
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "parameters": [
            {"id": "p1", "type_parameter": "pressure", "value": 3.0, "unit": "bar"}, # Warning
            {"id": "p2", "type_parameter": "temperature", "value": 100.0, "unit": "c"}
        ]
    }
    print_test_res("Inference Case B: Rule-based Warning", requests.post(f"{BASE_URL}/isaap/infer", json=payload_c), "warning")

if __name__ == "__main__":
    run_e2e()
