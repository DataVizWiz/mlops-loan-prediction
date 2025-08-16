"""Integration tests for the full customer segmentation pipeline."""

import pytest
import pandas as pd
from pathlib import Path

from customer_segmentation.data.generator import DataGenerator
from customer_segmentation.core.model import CustomerSegmentationModel
from customer_segmentation.core.predictor import Predictor
from customer_segmentation.utils.config import Config


class TestFullPipeline:
    """Integration tests for the complete customer segmentation pipeline."""
    
    def test_end_to_end_pipeline(self, temp_directory):
        """Test complete pipeline from data generation to prediction."""
        # Step 1: Generate data
        data_gen = DataGenerator(random_state=42)
        data = data_gen.generate_customer_data(n_samples=200)
        
        # Verify data quality
        assert len(data) == 200
        assert 'segment' in data.columns
        
        # Step 2: Train model
        model = CustomerSegmentationModel(random_state=42)
        X, y = model.preprocess_data(data)
        results = model.train_model(X, y)
        
        # Verify model training
        assert results['train_accuracy'] > 0.5
        assert results['test_accuracy'] > 0.5
        assert model.model is not None
        assert model.scaler is not None
        
        # Step 3: Save model
        model_path = temp_directory / "test_model.joblib"
        predictor = Predictor()
        predictor.save_model(
            model_path, model.model, model.scaler,
            model.feature_names, model.target_names
        )
        
        assert model_path.exists()
        
        # Step 4: Load model and make predictions
        loaded_predictor = Predictor(model_path)
        
        # Test single prediction
        test_customer = {
            'age': 35,
            'income': 75000,
            'spending_score': 80,
            'annual_purchases': 25,
            'years_as_customer': 2,
            'website_visits_per_month': 12,
            'customer_service_calls': 1,
            'avg_order_value': 120,
            'days_since_last_purchase': 15,
            'preferred_channel': 'Online',
            'region': 'North'
        }
        
        segment, probabilities = loaded_predictor.predict(test_customer)
        
        assert isinstance(segment, str)
        assert segment in ['High Value', 'Loyal', 'At Risk', 'Price Sensitive', 'New', 'Regular']
        assert isinstance(probabilities, dict)
        assert len(probabilities) == 6
        assert abs(sum(probabilities.values()) - 1.0) < 0.001  # probabilities sum to 1
    
    def test_pipeline_with_config(self, temp_directory):
        """Test pipeline using configuration management."""
        # Setup config
        config = Config()
        config.paths.base_dir = str(temp_directory)
        config.model.random_state = 123
        config.data.n_samples = 150
        config.create_directories()
        
        # Generate and save data
        data_gen = DataGenerator(random_state=config.model.random_state)
        data = data_gen.generate_customer_data(n_samples=config.data.n_samples)
        
        data_path = config.get_data_path("training_data.csv")
        data_gen.save_data(data, str(data_path))
        
        # Train model
        model = CustomerSegmentationModel(random_state=config.model.random_state)
        X, y = model.preprocess_data(data)
        results = model.train_model(X, y, test_size=config.model.test_size)
        
        # Save model
        model_path = config.get_model_path()
        predictor = Predictor()
        predictor.save_model(
            model_path, model.model, model.scaler,
            model.feature_names, model.target_names
        )
        
        # Verify all files exist
        assert data_path.exists()
        assert model_path.exists()
        assert config.paths.data_path.exists()
        assert config.paths.models_path.exists()
        
        # Test prediction with loaded model
        loaded_predictor = Predictor(model_path)
        feature_importance = loaded_predictor.get_feature_importance()
        
        assert len(feature_importance) > 0
        assert 'feature' in feature_importance.columns
        assert 'importance' in feature_importance.columns
    
    def test_data_validation_pipeline(self):
        """Test pipeline with data validation."""
        data_gen = DataGenerator(random_state=42)
        
        # Generate valid data
        valid_data = data_gen.generate_customer_data(n_samples=100)
        is_valid, issues = data_gen.validate_data(valid_data)
        
        assert is_valid
        assert len(issues) == 0
        
        # Train model with valid data
        model = CustomerSegmentationModel(random_state=42)
        X, y = model.preprocess_data(valid_data)
        results = model.train_model(X, y)
        
        assert results['train_accuracy'] > 0.0
        assert results['test_accuracy'] > 0.0
        
        # Test with invalid data
        invalid_data = valid_data.copy()
        invalid_data.loc[0, 'age'] = -5  # Invalid age
        
        is_valid, issues = data_gen.validate_data(invalid_data)
        assert not is_valid
        assert len(issues) > 0
    
    def test_batch_prediction_pipeline(self, temp_directory):
        """Test pipeline for batch predictions."""
        # Setup
        data_gen = DataGenerator(random_state=42)
        data = data_gen.generate_customer_data(n_samples=100)
        
        model = CustomerSegmentationModel(random_state=42)
        X, y = model.preprocess_data(data)
        model.train_model(X, y)
        
        # Save model
        model_path = temp_directory / "batch_test_model.joblib"
        predictor = Predictor()
        predictor.save_model(
            model_path, model.model, model.scaler,
            model.feature_names, model.target_names
        )
        
        # Create test customers for batch prediction
        test_customers = []
        for i in range(5):
            customer = {
                'age': 30 + i * 5,
                'income': 50000 + i * 10000,
                'spending_score': 50 + i * 10,
                'annual_purchases': 10 + i * 2,
                'years_as_customer': 1 + i,
                'website_visits_per_month': 5 + i,
                'customer_service_calls': i,
                'avg_order_value': 50 + i * 20,
                'days_since_last_purchase': 10 + i * 5,
                'preferred_channel': 'Online',
                'region': 'North'
            }
            test_customers.append(customer)
        
        # Load model and make batch predictions
        loaded_predictor = Predictor(model_path)
        batch_results = loaded_predictor.predict_batch(test_customers)
        
        assert len(batch_results) == 5
        for segment, probabilities in batch_results:
            assert isinstance(segment, str)
            assert isinstance(probabilities, dict)
            assert len(probabilities) == 6
    
    @pytest.mark.slow
    def test_large_dataset_pipeline(self):
        """Test pipeline with larger dataset."""
        # Generate larger dataset
        data_gen = DataGenerator(random_state=42)
        data = data_gen.generate_customer_data(n_samples=2000)
        
        # Verify data distribution
        segment_counts = data['segment'].value_counts()
        assert len(segment_counts) >= 4  # At least 4 different segments
        
        # Train model
        model = CustomerSegmentationModel(random_state=42)
        X, y = model.preprocess_data(data)
        results = model.train_model(X, y)
        
        # With more data, accuracy should be reasonable
        assert results['train_accuracy'] > 0.7
        assert results['test_accuracy'] > 0.7
        
        # Test feature importance
        if hasattr(model.model, 'coef_'):
            import numpy as np
            feature_importance = np.mean(np.abs(model.model.coef_), axis=0)
            assert len(feature_importance) == len(model.feature_names)
            assert feature_importance.max() > 0
    
    def test_model_persistence(self, temp_directory):
        """Test model persistence and consistency."""
        # Train model
        data_gen = DataGenerator(random_state=42)
        data = data_gen.generate_customer_data(n_samples=200)
        
        model = CustomerSegmentationModel(random_state=42)
        X, y = model.preprocess_data(data)
        model.train_model(X, y)
        
        # Save model
        model_path = temp_directory / "persistence_test_model.joblib"
        predictor = Predictor()
        predictor.save_model(
            model_path, model.model, model.scaler,
            model.feature_names, model.target_names
        )
        
        # Test customer
        test_customer = {
            'age': 45,
            'income': 80000,
            'spending_score': 70,
            'annual_purchases': 20,
            'years_as_customer': 3,
            'website_visits_per_month': 15,
            'customer_service_calls': 2,
            'avg_order_value': 150,
            'days_since_last_purchase': 25,
            'preferred_channel': 'Online',
            'region': 'South'
        }
        
        # Predict with original model
        original_segment, original_probs = model.predict_segment(test_customer)
        
        # Load model and predict
        loaded_predictor = Predictor(model_path)
        loaded_segment, loaded_probs = loaded_predictor.predict(test_customer)
        
        # Results should be identical
        assert original_segment == loaded_segment
        for segment in original_probs:
            assert abs(original_probs[segment] - loaded_probs[segment]) < 0.001