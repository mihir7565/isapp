# Inference API

A FastAPI-based service for predicting industrial equipment status based on sensor readings.

## 🏗️ Core Classes

### Data Models (`app/models/`)
- **`InputParameter`**: Represents a single sensor reading (e.g., pressure, temperature) with its value and unit.
- **`InputPayload`**: The incoming request object containing site context, asset identifiers, and a list of `InputParameter` readings.
- **`OutputResult`**: Captures the final predicted status and a formatted summary message.
- **`OutputPayload`**: The standard response contract including model metadata and the consolidated `OutputResult`.

### Business Logic (`app/services/`)
- **`EvaluatorService`**: The primary orchestrator that aggregates multiple readings, evaluates them against threshold rules, and generates human-readable alerts.

## 🚀 How to Run

### Local Execution
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the server:
   ```bash
   export PYTHONPATH=$PYTHONPATH:.
   uvicorn app.app:app --reload
   ```
   The API will be available at `http://localhost:8000/isaap/infer`.
   Health check: `http://localhost:8000/health_check`.

### Docker Execution
1. **Build the Image**:
   ```bash
   docker build -t inference-api .
   ```
2. **Run the Container**:
   ```bash
   docker run -d -p 8000:8000 --name inference-api-container inference-api
   ```

## 🧪 Testing
To run the validation test suite:
```bash
export PYTHONPATH=$PYTHONPATH:.
python3 tests/comprehensive_tests.py
```
