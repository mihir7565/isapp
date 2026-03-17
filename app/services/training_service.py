import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from ..exceptions.custom_exceptions import DataValidationError, ModelTrainingError, ResourceNotFoundError
from ..logger.logger import get_logger

logger = get_logger("app.services.training")

class TrainingService:
    def __init__(self, training_dir: str = "training"):
        self.training_dir = training_dir
        if not os.path.exists(self.training_dir):
            os.makedirs(self.training_dir)

    def process_and_save_data(self, csv_file, location_id: str, company_id: str, equipment_id: str):
        """
        Validates CSV, sorts feature columns, and saves to the training directory.
        """
        try:
            df = pd.read_csv(csv_file)
            
            # Check for NAs
            if df.isnull().values.any():
                raise DataValidationError("CSV contains missing (NA) values.")

            if 'label' not in df.columns:
                raise DataValidationError("CSV must contain a 'label' column.")

            # Identify sensor columns (all columns except 'label')
            feature_cols = [col for col in df.columns if col != 'label']
            
            # Sort feature columns by sensor_id (ascending)
            sorted_feature_cols = sorted(feature_cols)
            
            # Reorder DataFrame: label first, then sorted features
            df = df[['label'] + sorted_feature_cols]
            
            unique_id = f"{location_id}_{company_id}_{equipment_id}"
            save_path = os.path.join(self.training_dir, f"{unique_id}.csv")
            df.to_csv(save_path, index=False)
            
            logger.info(f"Training data saved to {save_path}")
            return save_path
        except DataValidationError:
            raise
        except Exception as e:
            logger.error(f"Error processing training data: {e}")
            raise ModelTrainingError(f"Failed to process training data: {str(e)}")

    def train_model(self, location_id: str, company_id: str, equipment_id: str):
        """
        Trains a Random Forest classifier on the saved training data.
        """
        unique_id = f"{location_id}_{company_id}_{equipment_id}"
        csv_path = os.path.join(self.training_dir, f"{unique_id}.csv")
        model_path = os.path.join(self.training_dir, f"{unique_id}.joblib")
        
        if not os.path.exists(csv_path):
            raise ResourceNotFoundError(f"No training data found for {unique_id}")

        try:
            df = pd.read_csv(csv_path)
            X = df.drop(columns=['label'])
            y = df['label']
            
            # Train model
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X, y)
            
            # Save model and feature names (to ensure consistent order during inference)
            model_info = {
                'model': model,
                'feature_names': list(X.columns)
            }
            joblib.dump(model_info, model_path)
            
            logger.info(f"Model trained and saved to {model_path}")
            return model_path
        except ResourceNotFoundError:
            raise
        except Exception as e:
            logger.error(f"Error training model for {unique_id}: {e}")
            raise ModelTrainingError(f"Failed to train model: {str(e)}")

    def get_model(self, location_id: str, company_id: str, equipment_id: str):
        """
        Loads the trained model and feature info if they exist.
        """
        unique_id = f"{location_id}_{company_id}_{equipment_id}"
        model_path = os.path.join(self.training_dir, f"{unique_id}.joblib")
        
        if os.path.exists(model_path):
            try:
                return joblib.load(model_path)
            except Exception as e:
                logger.error(f"Error loading model {model_path}: {e}")
        return None
