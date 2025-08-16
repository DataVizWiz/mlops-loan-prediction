"""Unit tests for DataGenerator class."""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from customer_segmentation.data.generator import DataGenerator


class TestDataGenerator:
    """Test cases for DataGenerator class."""
    
    def test_init(self):
        """Test DataGenerator initialization."""
        generator = DataGenerator(random_state=42)
        assert generator.random_state == 42
        assert generator.config is not None
    
    def test_generate_customer_data(self):
        """Test customer data generation."""
        generator = DataGenerator(random_state=42)
        data = generator.generate_customer_data(n_samples=100)
        
        # Check data structure
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 100
        
        # Check required columns
        expected_columns = [
            'age', 'income', 'spending_score', 'annual_purchases',
            'years_as_customer', 'website_visits_per_month',
            'customer_service_calls', 'avg_order_value',
            'days_since_last_purchase', 'segment',
            'preferred_channel', 'region'
        ]
        
        for col in expected_columns:
            assert col in data.columns
        
        # Check data types and ranges
        assert data['age'].min() >= 18
        assert data['age'].max() <= 80
        assert data['spending_score'].min() >= 1
        assert data['spending_score'].max() <= 100
        assert data['income'].min() >= 20000
        
        # Check categorical values
        assert all(data['preferred_channel'].isin(['Online', 'Store', 'Mobile']))
        assert all(data['region'].isin(['North', 'South', 'East', 'West']))
        
        # Check segments
        expected_segments = ['High Value', 'Loyal', 'At Risk', 'Price Sensitive', 'New', 'Regular']
        assert all(data['segment'].isin(expected_segments))
    
    def test_assign_segment(self):
        """Test segment assignment logic."""
        generator = DataGenerator(random_state=42)
        
        # Test High Value customer
        high_value_row = pd.Series({
            'income': 100000,
            'spending_score': 80,
            'annual_purchases': 25,
            'years_as_customer': 3,
            'days_since_last_purchase': 10,
            'customer_service_calls': 1
        })
        assert generator._assign_segment(high_value_row) == 'High Value'
        
        # Test New customer
        new_customer_row = pd.Series({
            'income': 50000,
            'spending_score': 60,
            'annual_purchases': 10,
            'years_as_customer': 0.5,
            'days_since_last_purchase': 30,
            'customer_service_calls': 1
        })
        assert generator._assign_segment(new_customer_row) == 'New'
        
        # Test At Risk customer
        at_risk_row = pd.Series({
            'income': 60000,
            'spending_score': 50,
            'annual_purchases': 8,
            'years_as_customer': 2,
            'days_since_last_purchase': 200,
            'customer_service_calls': 2
        })
        assert generator._assign_segment(at_risk_row) == 'At Risk'
    
    def test_save_and_load_data(self, temp_directory):
        """Test data saving and loading."""
        generator = DataGenerator(random_state=42)
        data = generator.generate_customer_data(n_samples=50)
        
        # Test CSV
        csv_path = temp_directory / "test_data.csv"
        generator.save_data(data, str(csv_path))
        loaded_data = generator.load_data(str(csv_path))
        
        assert len(loaded_data) == len(data)
        assert list(loaded_data.columns) == list(data.columns)
        
        # Test JSON
        json_path = temp_directory / "test_data.json"
        generator.save_data(data, str(json_path))
        loaded_json_data = generator.load_data(str(json_path))
        
        assert len(loaded_json_data) == len(data)
    
    def test_validate_data(self):
        """Test data validation."""
        generator = DataGenerator(random_state=42)
        
        # Valid data
        valid_data = generator.generate_customer_data(n_samples=10)
        is_valid, issues = generator.validate_data(valid_data)
        assert is_valid
        assert len(issues) == 0
        
        # Invalid data - missing columns
        invalid_data = valid_data.drop(columns=['age'])
        is_valid, issues = generator.validate_data(invalid_data)
        assert not is_valid
        assert len(issues) > 0
        assert "Missing columns" in issues[0]
        
        # Invalid data - out of range values
        invalid_range_data = valid_data.copy()
        invalid_range_data.loc[0, 'age'] = 150
        is_valid, issues = generator.validate_data(invalid_range_data)
        assert not is_valid
        assert any("Age values outside valid range" in issue for issue in issues)
    
    def test_get_data_summary(self):
        """Test data summary generation."""
        generator = DataGenerator(random_state=42)
        data = generator.generate_customer_data(n_samples=50)
        
        summary = generator.get_data_summary(data)
        
        assert summary['n_samples'] == 50
        assert summary['n_features'] == 12  # 11 features + segment
        assert 'segment_distribution' in summary
        assert 'feature_types' in summary
        assert 'missing_values' in summary
        assert 'numeric_summary' in summary
    
    def test_reproducibility(self):
        """Test that data generation is reproducible."""
        generator1 = DataGenerator(random_state=42)
        generator2 = DataGenerator(random_state=42)
        
        data1 = generator1.generate_customer_data(n_samples=100)
        data2 = generator2.generate_customer_data(n_samples=100)
        
        # DataFrames should be identical
        pd.testing.assert_frame_equal(data1, data2)
    
    def test_load_nonexistent_file(self):
        """Test loading non-existent file raises appropriate error."""
        generator = DataGenerator()
        
        with pytest.raises(FileNotFoundError):
            generator.load_data("nonexistent_file.csv")
    
    def test_unsupported_file_format(self, temp_directory):
        """Test handling of unsupported file formats."""
        generator = DataGenerator()
        data = generator.generate_customer_data(n_samples=10)
        
        unsupported_path = temp_directory / "test.txt"
        
        with pytest.raises(ValueError, match="Unsupported file format"):
            generator.save_data(data, str(unsupported_path))
        
        # Create a file with unsupported extension for loading test
        unsupported_path.touch()
        with pytest.raises(ValueError, match="Unsupported file format"):
            generator.load_data(str(unsupported_path))