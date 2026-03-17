import asyncio
import random
from datetime import datetime, timedelta
import httpx
import os
import csv
from app.app import app

async def run_tests():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as ac:
        companies = ["comp1", "comp2"]
        locations = ["locA", "locB"]
        equipments = ["eq001", "eq002", "eq003"]
        
        base_time = datetime.now()
        
        print("Generating 100 readings...")
        for i in range(100):
            cid = random.choice(companies)
            lid = random.choice(locations)
            eid = random.choice(equipments)
            
            timestamp = (base_time + timedelta(minutes=i)).isoformat()
            
            payload = {
                "location_id": lid,
                "location_name": f"Location {lid}",
                "industry_type_id": "ind01",
                "industry_type": "Manufacturing",
                "company_id": cid,
                "company_name": f"Company {cid}",
                "equipment_id": eid,
                "equipment_type": "Motor",
                "timestamp": timestamp,
                "parameters": [
                    {"id": "temp", "type_parameter": "Temperature", "value": random.uniform(20, 100), "unit": "C"},
                    {"id": "vib", "type_parameter": "Vibration", "value": random.uniform(0, 10), "unit": "mm/s"},
                    {"id": "press", "type_parameter": "Pressure", "value": random.uniform(1, 5), "unit": "bar"}
                ]
            }
            
            response = await ac.post("/isaap/infer", json=payload)
            if response.status_code != 200:
                print(f"Error at reading {i}: {response.text}")
                break
        
        print("Readings generated successfully.")

def verify_files():
    reading_dir = "reading"
    if not os.path.exists(reading_dir):
        print(f"Error: {reading_dir} directory not found.")
        return

    files = os.listdir(reading_dir)
    print(f"Found {len(files)} files in {reading_dir}:")
    for f in files:
        if f.endswith(".csv"):
            path = os.path.join(reading_dir, f)
            with open(path, 'r') as csvfile:
                reader = csv.reader(csvfile)
                rows = list(reader)
                print(f" - {f}: {len(rows)-1} readings, headers: {rows[0]}")
                # Ensure headers are sorted (excluding timestamp)
                params_in_header = rows[0][1:]
                expected_params = sorted(["temp", "vib", "press"])
                if params_in_header != expected_params:
                    print(f"   WARNING: Headers not sorted correctly! Got {params_in_header}, expected {expected_params}")

if __name__ == "__main__":
    asyncio.run(run_tests())
    verify_files()
