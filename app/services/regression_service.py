import os
import csv
import numpy as np
from datetime import datetime, timedelta
from dateutil import parser
from sklearn.linear_model import LinearRegression
from ..utils.rules import get_status_for_reading
from ..exceptions.custom_exceptions import ResourceNotFoundError, ModelInferenceError
from ..logger.logger import get_logger

logger = get_logger("app.services.regression")

class RegressionService:
    def __init__(self, reading_dir: str = "reading"):
        self.reading_dir = reading_dir

    def _get_historical_data(self, company_id: str, location_id: str, equipment_id: str):
        unique_id = f"{company_id}_{location_id}_{equipment_id}"
        file_path = os.path.join(self.reading_dir, f"{unique_id}.csv")
        
        if not os.path.exists(file_path):
            raise ResourceNotFoundError(f"Historical data not found for {unique_id}")

        data = []
        try:
            with open(file_path, 'r') as f:
                reader = csv.DictReader(f)
                headers = reader.fieldnames
                for row in reader:
                    parsed_row = {}
                    try:
                        parsed_row['timestamp_dt'] = parser.isoparse(row['timestamp'])
                        for h in headers:
                            if h != 'timestamp':
                                parsed_row[h] = float(row[h])
                        data.append(parsed_row)
                    except (ValueError, TypeError, KeyError):
                        continue
        except Exception as e:
            logger.error(f"Error reading CSV {file_path}: {e}")
            
        return headers, data

    def evaluate_trend(self, company_id: str, location_id: str, equipment_id: str, parameter_id: str, type_parameter: str, unit: str):
        try:
            headers, data = self._get_historical_data(company_id, location_id, equipment_id)
        except ResourceNotFoundError:
            return None
        
        if not data or len(data) < 20:
            return None

        # Logic: Once 60 points or at least one hour whichever is higher
        first_ts = data[0]['timestamp_dt']
        last_ts = data[-1]['timestamp_dt']
        duration_hours = (last_ts - first_ts).total_seconds() / 3600
        
        if len(data) < 60 or duration_hours < 1:
            return None

        # Sliding window of most recent 40 minutes based on last point
        window_end = last_ts
        window_start = window_end - timedelta(minutes=40)
        
        window_data = [d for d in data if d['timestamp_dt'] >= window_start]
        
        if len(window_data) < 10: 
            return None

        # Prepare Features (X) and Target (y)
        # Features: Time (seconds from window start) + All other numeric parameters
        # We'll use all columns except timestamp and the current parameter's future as features? 
        # Actually, standard multivariate OLS for time series usually uses lags or other sensors.
        # User said "monitors the all column", I will use all sensors as features to predict the target.
        
        sensor_cols = [h for h in headers if h != 'timestamp']
        if parameter_id not in sensor_cols:
            return None

        start_time = window_data[0]['timestamp_dt']
        
        # Prepare training matrix
        X = []
        y = []
        for d in window_data:
            time_feat = (d['timestamp_dt'] - start_time).total_seconds()
            # Features: [Time, P1, P2, ...]
            # To predict P_target, we'll use [Time, P_other1, P_other2, ...]
            feats = [time_feat]
            for col in sensor_cols:
                if col != parameter_id:
                    feats.append(d[col])
            X.append(feats)
            y.append(d[parameter_id])

        X = np.array(X)
        y = np.array(y)

        try:
            model = LinearRegression()
            model.fit(X, y)
            
            # Calculate standard error of regression (root mean squared error)
            y_pred_train = model.predict(X)
            mse = np.mean((y - y_pred_train) ** 2)
            se = np.sqrt(mse) if mse > 0 else 0.0

            # Predict value 30 minutes in the future
            future_time_feat = (last_ts + timedelta(minutes=30) - start_time).total_seconds()
            curr_feats = [future_time_feat]
            for col in sensor_cols:
                if col != parameter_id:
                    curr_feats.append(window_data[-1][col])
            
            predicted_value = model.predict([curr_feats])[0]
            
            # Get critical threshold
            from ..utils.rules import get_critical_threshold
            critical_threshold = get_critical_threshold(type_parameter, unit)
            
            # Calculate probability of exceeding threshold
            # P(y > threshold) > 0.9 <=> (predicted_value - threshold) / se > 1.282
            # Assuming upper threshold (which all current rules are)
            is_high_risk = False
            probability = 0.5 # Default if se=0 and pred=threshold
            
            if se > 0:
                z_score = (predicted_value - critical_threshold) / se
                # Simple approximation or just check z_score > 1.282 for 90%
                is_high_risk = z_score > 1.282
                # Rough probability estimation (optional, but good for logs)
                import math
                probability = 0.5 * (1 + math.erf(z_score / math.sqrt(2)))
            else:
                is_high_risk = predicted_value >= critical_threshold
                probability = 1.0 if predicted_value > critical_threshold else 0.0

            if predicted_value >= critical_threshold or is_high_risk:
                logger.info(f"Regression Hit for {parameter_id}: pred={predicted_value:.2f}, prob={probability:.2f}, risk={is_high_risk}")
                return {
                    "parameter_id": parameter_id,
                    "predicted_value": predicted_value,
                    "probability": probability,
                    "is_high_risk": is_high_risk,
                    "status": "regression_critical"
                }
        except Exception as e:
            logger.error(f"Regression error for {parameter_id}: {e}")
            raise ModelInferenceError(f"Multivariate regression failed: {str(e)}")
