"""Pytest configuration and fixtures."""

import pytest
import tempfile
import pandas as pd
from pathlib import Path
from unittest.mock import Mock

from customer_segmentation.data.generator import DataGenerator
from customer_segmentation.core.model import CustomerSegmentationModel
from customer_segmentation.utils.config import Config


@pytest.fixture
def sample_customer_data():
    """Fixture providing sample customer data."""
    return {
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


@pytest.fixture
def sample_dataset():
    """Fixture providing a small sample dataset."""
    data_gen = DataGenerator(random_state=42)
    return data_gen.generate_customer_data(n_samples=100)


@pytest.fixture
def trained_model(sample_dataset):
    """Fixture providing a trained model."""
    model = CustomerSegmentationModel(random_state=42)
    X, y = model.preprocess_data(sample_dataset)
    model.train_model(X, y)
    return model


@pytest.fixture
def temp_directory():
    """Fixture providing a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)


@pytest.fixture
def config():
    """Fixture providing a test configuration."""
    return Config()


@pytest.fixture
def mock_model():
    """Fixture providing a mock model for testing."""
    model = Mock()
    model.predict.return_value = ['Regular']
    model.predict_proba.return_value = [[0.1, 0.2, 0.7, 0.0, 0.0, 0.0]]
    model.classes_ = ['At Risk', 'High Value', 'Regular', 'Loyal', 'New', 'Price Sensitive']
    return model