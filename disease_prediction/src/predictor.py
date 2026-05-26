import os
import logging
import joblib
import pandas as pd

logger = logging.getLogger(__name__)

class Predictor:
    """
    Class responsible for saving/loading models and making predictions.
    """
    
    def __init__(self, models_dir="models/saved_models"):
        self.models_dir = models_dir
        os.makedirs(self.models_dir, exist_ok=True)

    def save_model(self, model, scaler, feature_names: list, model_name: str, dataset_name: str):
        """
        Save model, scaler, and feature names to disk using joblib.
        """
        logger.info(f"Saving model {model_name} for {dataset_name}...")
        try:
            safe_model_name = model_name.replace(" ", "_")
            filepath = os.path.join(self.models_dir, f"{dataset_name}_{safe_model_name}.pkl")
            
            data_to_save = {
                'model': model,
                'scaler': scaler,
                'feature_names': feature_names
            }
            joblib.dump(data_to_save, filepath)
            logger.info(f"Model saved successfully at {filepath}")
            return filepath
        except Exception as e:
            logger.error(f"Error saving model: {str(e)}")
            raise

    def load_model(self, model_name: str, dataset_name: str) -> dict:
        """
        Load model and related objects from pickle file.
        """
        logger.info(f"Loading model {model_name} for {dataset_name}...")
        try:
            safe_model_name = model_name.replace(" ", "_")
            filepath = os.path.join(self.models_dir, f"{dataset_name}_{safe_model_name}.pkl")
            if not os.path.exists(filepath):
                raise FileNotFoundError(f"Model file not found: {filepath}")
                
            data = joblib.load(filepath)
            return data
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            raise

    def predict_single(self, patient_data: dict, model_name: str, dataset_name: str) -> dict:
        """
        Preprocess input dict and return prediction.
        """
        try:
            data = self.load_model(model_name, dataset_name)
            model = data['model']
            scaler = data['scaler']
            feature_names = data['feature_names']
            
            # Convert dict to dataframe
            df_input = pd.DataFrame([patient_data])
            
            # Ensure correct columns and order
            # Fill missing columns with 0 or mean (for simplicity, assume exact input provided)
            for col in feature_names:
                if col not in df_input.columns:
                    df_input[col] = 0.0
            df_input = df_input[feature_names]
            
            # Scale
            if scaler:
                X_scaled = scaler.transform(df_input)
            else:
                X_scaled = df_input.values
                
            prediction = model.predict(X_scaled)[0]
            if hasattr(model, "predict_proba"):
                prob = model.predict_proba(X_scaled)[0][1]
            else:
                prob = float(prediction)
                
            risk_level = "High" if prob > 0.7 else "Medium" if prob > 0.3 else "Low"
            
            advice = "Please consult a doctor immediately." if prediction == 1 else "Maintain a healthy lifestyle."
            
            return {
                'prediction': int(prediction),
                'probability': float(prob),
                'risk_level': risk_level,
                'advice': advice
            }
        except Exception as e:
            logger.error(f"Error in single prediction: {str(e)}")
            raise

    def predict_batch(self, df: pd.DataFrame, model_name: str, dataset_name: str) -> pd.DataFrame:
        """
        Predict for multiple patients.
        """
        try:
            data = self.load_model(model_name, dataset_name)
            model = data['model']
            scaler = data['scaler']
            feature_names = data['feature_names']
            
            # Ensure features match
            X = df.copy()
            for col in feature_names:
                if col not in X.columns:
                    X[col] = 0.0
            X = X[feature_names]
            
            if scaler:
                X_scaled = scaler.transform(X)
            else:
                X_scaled = X.values
                
            predictions = model.predict(X_scaled)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(X_scaled)[:, 1]
            else:
                probs = predictions.astype(float)
                
            df_out = df.copy()
            df_out['Prediction'] = predictions
            df_out['Probability'] = probs
            
            return df_out
        except Exception as e:
            logger.error(f"Error in batch prediction: {str(e)}")
            raise
