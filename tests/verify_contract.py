import json
from fastapi.testclient import TestClient
from app.app import app

client = TestClient(app)

def test_isaap_status_contract():
    payload = {
        "location_id": "loc_001",
        "location_name": "plant_a_zone_3",
        "industry_type_id": "ind_001",
        "industry_type": "steel",
        "company_id": "cmp_001",
        "company_name": "tyche industries pvt ltd",
        "equipment_id": "eq_001",
        "equipment_type": "reactor",
        "timestamp": "2026-02-03T10:15:30Z",
        "parameters": [
            {
                "id": "param_001",
                "type_parameter": "pressure",
                "value": 2.3,
                "unit": "bar"
            },
            {
                "id": "param_006",
                "type_parameter": "temperature",
                "value": 150,
                "unit": "c"
            }
        ]
    }

    response = client.post("/isaap/infer", json=payload)
    
    print(f"Status Code: {response.status_code}")
    print(f"Response Body: {json.dumps(response.json(), indent=2)}")

    assert response.status_code == 200
    data = response.json()
    
    # Verify top-level structure
    assert "location_id" in data
    assert "industry_type_id" in data
    assert "company_id" in data
    assert "equipment_id" in data
    assert "model_id" in data
    assert "model_type" in data
    assert "timestamp" in data
    assert "result" in data
    
    # Verify nested result structure
    result = data["result"]
    assert "status" in result
    assert "message" in result
    
    # Verify values for the specific case (150c is critical)
    assert result["status"] == "critical"
    assert "critical" in result["message"].lower()

if __name__ == "__main__":
    try:
        test_isaap_status_contract()
        print("\nVerification PASSED!")
    except Exception as e:
        print(f"\nVerification FAILED: {e}")
        exit(1)
