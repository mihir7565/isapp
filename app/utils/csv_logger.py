import os
import csv
from datetime import datetime
from ..models.input import InputPayload

def log_reading(payload: InputPayload):
    """
    Logs equipment readings to a unique CSV file based on company, location, and equipment IDs.
    """
    reading_dir = os.path.join(os.getcwd(), "reading")
    if not os.path.exists(reading_dir):
        os.makedirs(reading_dir)

    unique_id = f"{payload.company_id}_{payload.location_id}_{payload.equipment_id}"
    file_path = os.path.join(reading_dir, f"{unique_id}.csv")

    # Sort parameters by ID in ascending order
    sorted_parameters = sorted(payload.parameters, key=lambda p: p.id)
    parameter_ids = [p.id for p in sorted_parameters]
    headers = ["timestamp"] + parameter_ids

    file_exists = os.path.isfile(file_path)

    try:
        with open(file_path, mode='a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            
            # If file is new, write headers first
            if not file_exists:
                writer.writerow(headers)
            
            # Prepare row data: timestamp followed by values in ascending order of parameter IDs
            row = [payload.timestamp] + [p.value for p in sorted_parameters]
            writer.writerow(row)
    except IOError as e:
        # We can import logger or just let it bubble up; app.py already catches it.
        # But for SOLID, it's better to explicitly raise a custom exception if we had one for I/O,
        # or just raise it.
        raise Exception(f"Failed to write to CSV log: {str(e)}")
