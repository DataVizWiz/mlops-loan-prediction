"""Predictor class for making customer segment predictions."""

import pickle
from pathlib import Path
from typing import Dict, Any, Tuple, Union, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

from customer_segmentation.utils.config import Config


class Predictor:
    """
    Predictor class for loading trained models and making predictions.
    
    This class handles model loading, preprocessing, and prediction
    in a production-ready manner.
    """
    
    def __init__(self, model_path: Optional[Union[str, Path]] = None):
        """
        Initialize the predictor.
        
        Args:
            model_path: Path to the trained model file
        """
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.target_names = None
        self.config = Config()
        
        if model_path:
            self.load_model(model_path)
    
    def load_model(self, model_path: Union[str, Path]) -> None:
        """
        Load a trained model from disk.
        
        Args:
            model_path: Path to the model file
            
        Raises:
            FileNotFoundError: If model file doesn't exist
            ValueError: If model file is corrupted or invalid
        """
        model_path = Path(model_path)
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            model_data = joblib.load(model_path)
            
            self.model = model_data['model']
            self.scaler = model_data['scaler']
            self.feature_names = model_data['feature_names']
            self.target_names = model_data['target_names']
            
        except Exception as e:
            raise ValueError(f"Failed to load model: {e}")
    
    def save_model(self, model_path: Union[str, Path], 
                   model, scaler, feature_names, target_names) -> None:
        """
        Save a trained model to disk.
        
        Args:
            model_path: Path where to save the model
            model: Trained model object
            scaler: Fitted scaler object
            feature_names: List of feature names
            target_names: List of target names
        """
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        
        model_data = {
            'model': model,
            'scaler': scaler,
            'feature_names': feature_names,
            'target_names': target_names
        }
        
        joblib.dump(model_data, model_path)
    
    def preprocess_data(self, data: Dict[str, Any]) -> pd.DataFrame:
        """
        Preprocess input data for prediction.
        
        Args:
            data: Dictionary with customer features
            
        Returns:
            Preprocessed DataFrame ready for prediction
            
        Raises:
            ValueError: If required features are missing
        """
        if self.feature_names is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Convert to DataFrame
        df = pd.DataFrame([data])
        
        # Handle categorical encoding
        categorical_features = ['preferred_channel', 'region']
        df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=True)
        
        # Ensure all required columns are present
        for col in self.feature_names:
            if col not in df_encoded.columns:
                df_encoded[col] = 0
        
        # Reorder columns to match training data
        df_encoded = df_encoded[self.feature_names]
        
        return df_encoded
    
    def predict(self, data: Dict[str, Any]) -> Tuple[str, Dict[str, float]]:
        """
        Make a prediction for a single customer.
        
        Args:
            data: Dictionary with customer features
            
        Returns:
            Tuple of (predicted_segment, prediction_probabilities)
            
        Raises:
            ValueError: If model is not loaded or data is invalid
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # Preprocess the data
        df_processed = self.preprocess_data(data)
        
        # Scale features
        df_scaled = self.scaler.transform(df_processed)
        
        # Make prediction
        prediction = self.model.predict(df_scaled)[0]
        probabilities = self.model.predict_proba(df_scaled)[0]
        
        # Create probability dictionary
        prob_dict = dict(zip(self.model.classes_, probabilities))
        
        return prediction, prob_dict
    
    def predict_batch(self, data_list: list) -> list:
        """
        Make predictions for multiple customers.
        
        Args:
            data_list: List of customer data dictionaries
            
        Returns:
            List of (prediction, probabilities) tuples
        """
        results = []
        for data in data_list:
            prediction, probabilities = self.predict(data)
            results.append((prediction, probabilities))
        
        return results
    
    def get_feature_importance(self, top_n: int = 10) -> pd.DataFrame:
        """
        Get feature importance from the loaded model.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importance
        """
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        # For logistic regression, use mean absolute coefficient
        importance = np.mean(np.abs(self.model.coef_), axis=0)
        
        feature_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        return feature_df
    
    def validate_input(self, data: Dict[str, Any]) -> bool:
        """
        Validate input data format and values.
        
        Args:
            data: Customer data dictionary
            
        Returns:
            True if valid, False otherwise
        """
        required_fields = [
            'age', 'income', 'spending_score', 'annual_purchases',
            'years_as_customer', 'website_visits_per_month',
            'customer_service_calls', 'avg_order_value',
            'days_since_last_purchase', 'preferred_channel', 'region'
        ]
        
        # Check if all required fields are present
        for field in required_fields:
            if field not in data:
                return False
        
        # Validate data types and ranges
        try:
            # Numeric validations
            if not (18 <= data['age'] <= 100):
                return False
            if not (0 <= data['income'] <= 1000000):
                return False
            if not (1 <= data['spending_score'] <= 100):
                return False
            if not (0 <= data['annual_purchases'] <= 365):
                return False
            if not (0 <= data['years_as_customer'] <= 50):
                return False
            
            # Categorical validations
            valid_channels = ['Online', 'Store', 'Mobile']
            valid_regions = ['North', 'South', 'East', 'West']
            
            if data['preferred_channel'] not in valid_channels:
                return False
            if data['region'] not in valid_regions:
                return False
            
        except (TypeError, ValueError):
            return False
        
        return True