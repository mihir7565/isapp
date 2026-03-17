import asyncio
import httpx
import os
import shutil
import random
from datetime import datetime, timedelta
from app.app import app

async def run_large_scale_test():
    # Clear old readings
    if os.path.exists("reading"):
        shutil.rmtree("reading")
    os.makedirs("reading")

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        cid, lid, eid = "test_comp", "test_loc", "test_eq"
        
        # Generate 70 points, 1 minute apart
        base_time = datetime.now() - timedelta(hours=2)
        
        print("Generating 70 readings with 14 sensors (4x Temp, 4x Press, 3x Vib, 3x Gas)...")
        for i in range(70):
            timestamp = (base_time + timedelta(minutes=i)).isoformat()
            
            # Simulate a trend on temp1 that depends on other sensors
            # temp1 rises, others have random noise or small trends
            vib_val = 2.0 + (i * 0.05)
            press_val = 1.0 + (i * 0.01)
            temp1 = 80.0 + (i * 0.9) + (vib_val * 1.5)
            
            parameters = []
            # 4 Temperature sensors
            parameters.append({"id": "temp1", "type_parameter": "Temperature", "value": temp1, "unit": "c"})
            for j in range(2, 5):
                parameters.append({"id": f"temp{j}", "type_parameter": "Temperature", "value": 70 + random.uniform(-1, 1), "unit": "c"})
            
            # 4 Pressure sensors
            for j in range(1, 5):
                parameters.append({"id": f"press{j}", "type_parameter": "Pressure", "value": press_val + random.uniform(-0.1, 0.1), "unit": "bar"})
            
            # 3 Vibration sensors
            for j in range(1, 4):
                parameters.append({"id": f"vib{j}", "type_parameter": "Vibration", "value": vib_val + random.uniform(-0.2, 0.2), "unit": "mm/s"})
            
            # 3 Gas PPM sensors
            for j in range(1, 4):
                parameters.append({"id": f"gas{j}", "type_parameter": "Gas_PPM", "value": 1.0 + random.uniform(0, 2), "unit": "ppm"})
            
            payload = {
                "location_id": lid,
                "location_name": "Test Loc",
                "industry_type_id": "ind01",
                "industry_type": "Manufacturing",
                "company_id": cid,
                "company_name": "Test Comp",
                "equipment_id": eid,
                "equipment_type": "Motor",
                "timestamp": timestamp,
                "parameters": parameters
            }
            
            response = await ac.post("/isaap/infer", json=payload)
            data = response.json()
            
            if i == 69:
                print(f"Reading {i}: temp1={temp1:.1f}, status={data['result']['status']}, model={data['model_id']}")
                if data["model_id"] == "model_002":
                    print("SUCCESS: Multivariate regression flagged temp1 trend across 14 sensors!")
                    print(f"Prediction result: {data['result']['message']}")
                else:
                    print(f"Note: i={i}, model={data['model_id']}, status={data['result']['status']}")

if __name__ == "__main__":
    asyncio.run(run_large_scale_test())
