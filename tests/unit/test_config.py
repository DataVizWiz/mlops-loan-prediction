"""Unit tests for Config class."""

import pytest
import json
import os
from pathlib import Path

from customer_segmentation.utils.config import Config, ModelConfig, DataConfig, PathConfig


class TestConfig:
    """Test cases for Config class."""
    
    def test_init_default(self):
        """Test Config initialization with defaults."""
        config = Config()
        
        assert config.model.random_state == 42
        assert config.data.n_samples == 5000
        assert config.paths.base_dir == "."
        assert config.logging.level == "INFO"
    
    def test_model_config(self):
        """Test ModelConfig dataclass."""
        model_config = ModelConfig(
            random_state=123,
            test_size=0.3,
            max_iter=500
        )
        
        assert model_config.random_state == 123
        assert model_config.test_size == 0.3
        assert model_config.max_iter == 500
        assert model_config.multi_class == 'ovr'  # default value
    
    def test_data_config(self):
        """Test DataConfig dataclass."""
        data_config = DataConfig(n_samples=1000)
        
        assert data_config.n_samples == 1000
        assert len(data_config.categorical_features) == 2
        assert len(data_config.numerical_features) == 9
        assert 'preferred_channel' in data_config.categorical_features
        assert 'age' in data_config.numerical_features
    
    def test_path_config(self):
        """Test PathConfig dataclass."""
        path_config = PathConfig(base_dir="/tmp")
        
        assert path_config.base_dir == "/tmp"
        assert str(path_config.base_path) == "/tmp"
        assert str(path_config.data_path) == "/tmp/data"
        assert str(path_config.models_path) == "/tmp/models"
    
    def test_load_from_env(self, monkeypatch):
        """Test loading configuration from environment variables."""
        # Set environment variables
        monkeypatch.setenv('CS_RANDOM_STATE', '123')
        monkeypatch.setenv('CS_TEST_SIZE', '0.3')
        monkeypatch.setenv('CS_N_SAMPLES', '1000')
        monkeypatch.setenv('CS_BASE_DIR', '/tmp/test')
        monkeypatch.setenv('CS_LOG_LEVEL', 'DEBUG')
        
        config = Config()
        
        assert config.model.random_state == 123
        assert config.model.test_size == 0.3
        assert config.data.n_samples == 1000
        assert config.paths.base_dir == '/tmp/test'
        assert config.logging.level == 'DEBUG'
    
    def test_save_and_load_config_json(self, temp_directory):
        """Test saving and loading configuration as JSON."""
        config = Config()
        config.model.random_state = 999
        config.data.n_samples = 2000
        
        config_file = temp_directory / "config.json"
        config.save_to_file(str(config_file))
        
        # Load new config from file
        new_config = Config(str(config_file))
        
        assert new_config.model.random_state == 999
        assert new_config.data.n_samples == 2000
    
    def test_save_and_load_config_yaml(self, temp_directory):
        """Test saving and loading configuration as YAML."""
        pytest.importorskip("yaml")  # Skip if yaml not available
        
        config = Config()
        config.model.max_iter = 2000
        config.logging.level = "WARNING"
        
        config_file = temp_directory / "config.yaml"
        config.save_to_file(str(config_file))
        
        # Load new config from file
        new_config = Config(str(config_file))
        
        assert new_config.model.max_iter == 2000
        assert new_config.logging.level == "WARNING"
    
    def test_load_nonexistent_config(self):
        """Test loading non-existent config file raises error."""
        with pytest.raises(FileNotFoundError):
            Config("nonexistent_config.json")
    
    def test_unsupported_config_format(self, temp_directory):
        """Test unsupported config file format."""
        config_file = temp_directory / "config.txt"
        config_file.write_text("invalid config")
        
        with pytest.raises(ValueError, match="Unsupported config file format"):
            Config(str(config_file))
    
    def test_create_directories(self, temp_directory):
        """Test directory creation."""
        config = Config()
        config.paths.base_dir = str(temp_directory)
        config.paths.__post_init__()  # Reinitialize paths
        
        config.create_directories()
        
        assert config.paths.data_path.exists()
        assert config.paths.models_path.exists()
        assert config.paths.logs_path.exists()
        assert config.paths.reports_path.exists()
    
    def test_get_model_path(self):
        """Test model path generation."""
        config = Config()
        
        default_path = config.get_model_path()
        assert default_path.name == "customer_segmentation_model.joblib"
        
        custom_path = config.get_model_path("my_model.pkl")
        assert custom_path.name == "my_model.pkl"
    
    def test_get_data_path(self):
        """Test data path generation."""
        config = Config()
        
        data_path = config.get_data_path("customers.csv")
        assert data_path.name == "customers.csv"
        assert "data" in str(data_path)
    
    def test_get_report_path(self):
        """Test report path generation."""
        config = Config()
        
        report_path = config.get_report_path("analysis.html")
        assert report_path.name == "analysis.html"
        assert "reports" in str(report_path)
    
    def test_to_dict(self):
        """Test configuration to dictionary conversion."""
        config = Config()
        config.model.random_state = 123
        
        config_dict = config.to_dict()
        
        assert isinstance(config_dict, dict)
        assert config_dict['model']['random_state'] == 123
        assert 'data' in config_dict
        assert 'paths' in config_dict
        assert 'logging' in config_dict
    
    def test_partial_config_loading(self, temp_directory):
        """Test loading partial configuration file."""
        # Create a config file with only model section
        partial_config = {
            "model": {
                "random_state": 777,
                "max_iter": 1500
            }
        }
        
        config_file = temp_directory / "partial_config.json"
        with open(config_file, 'w') as f:
            json.dump(partial_config, f)
        
        config = Config(str(config_file))
        
        # Model config should be updated
        assert config.model.random_state == 777
        assert config.model.max_iter == 1500
        
        # Other configs should have defaults
        assert config.data.n_samples == 5000  # default
        assert config.logging.level == "INFO"  # default