"""Configuration management for customer segmentation."""

import os
from pathlib import Path
from typing import Dict, Any, Optional
import json
from dataclasses import dataclass, asdict
import yaml


@dataclass
class ModelConfig:
    """Model configuration parameters."""
    random_state: int = 42
    test_size: float = 0.2
    max_iter: int = 1000
    multi_class: str = 'ovr'
    solver: str = 'lbfgs'


@dataclass
class DataConfig:
    """Data configuration parameters."""
    n_samples: int = 5000
    validation_split: float = 0.1
    categorical_features: list = None
    numerical_features: list = None
    
    def __post_init__(self):
        if self.categorical_features is None:
            self.categorical_features = ['preferred_channel', 'region']
        
        if self.numerical_features is None:
            self.numerical_features = [
                'age', 'income', 'spending_score', 'annual_purchases',
                'years_as_customer', 'website_visits_per_month',
                'customer_service_calls', 'avg_order_value',
                'days_since_last_purchase'
            ]


@dataclass
class PathConfig:
    """Path configuration."""
    base_dir: str = "."
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    reports_dir: str = "reports"
    
    def __post_init__(self):
        self.base_path = Path(self.base_dir)
        self.data_path = self.base_path / self.data_dir
        self.models_path = self.base_path / self.models_dir
        self.logs_path = self.base_path / self.logs_dir
        self.reports_path = self.base_path / self.reports_dir


@dataclass
class LoggingConfig:
    """Logging configuration."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file_handler: bool = True
    console_handler: bool = True


class Config:
    """
    Main configuration class for customer segmentation.
    
    This class manages all configuration parameters and provides
    methods to load/save configurations from/to files.
    """
    
    def __init__(self, config_file: Optional[str] = None):
        """
        Initialize configuration.
        
        Args:
            config_file: Path to configuration file
        """
        self.model = ModelConfig()
        self.data = DataConfig()
        self.paths = PathConfig()
        self.logging = LoggingConfig()
        
        if config_file:
            self.load_from_file(config_file)
        else:
            self._load_from_env()
    
    def _load_from_env(self) -> None:
        """Load configuration from environment variables."""
        # Model config
        self.model.random_state = int(os.getenv('CS_RANDOM_STATE', self.model.random_state))
        self.model.test_size = float(os.getenv('CS_TEST_SIZE', self.model.test_size))
        self.model.max_iter = int(os.getenv('CS_MAX_ITER', self.model.max_iter))
        
        # Data config
        self.data.n_samples = int(os.getenv('CS_N_SAMPLES', self.data.n_samples))
        self.data.validation_split = float(os.getenv('CS_VALIDATION_SPLIT', self.data.validation_split))
        
        # Path config
        self.paths.base_dir = os.getenv('CS_BASE_DIR', self.paths.base_dir)
        self.paths.data_dir = os.getenv('CS_DATA_DIR', self.paths.data_dir)
        self.paths.models_dir = os.getenv('CS_MODELS_DIR', self.paths.models_dir)
        
        # Logging config
        self.logging.level = os.getenv('CS_LOG_LEVEL', self.logging.level)
        
        # Reinitialize path config
        self.paths.__post_init__()
    
    def load_from_file(self, config_file: str) -> None:
        """
        Load configuration from a file.
        
        Args:
            config_file: Path to configuration file (JSON or YAML)
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config file format is not supported
        """
        config_path = Path(config_file)
        
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        
        with open(config_path, 'r') as f:
            if config_path.suffix == '.json':
                config_data = json.load(f)
            elif config_path.suffix in ['.yml', '.yaml']:
                config_data = yaml.safe_load(f)
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")
        
        # Update configurations
        if 'model' in config_data:
            for key, value in config_data['model'].items():
                if hasattr(self.model, key):
                    setattr(self.model, key, value)
        
        if 'data' in config_data:
            for key, value in config_data['data'].items():
                if hasattr(self.data, key):
                    setattr(self.data, key, value)
        
        if 'paths' in config_data:
            for key, value in config_data['paths'].items():
                if hasattr(self.paths, key):
                    setattr(self.paths, key, value)
            self.paths.__post_init__()
        
        if 'logging' in config_data:
            for key, value in config_data['logging'].items():
                if hasattr(self.logging, key):
                    setattr(self.logging, key, value)
    
    def save_to_file(self, config_file: str) -> None:
        """
        Save configuration to a file.
        
        Args:
            config_file: Path where to save configuration
        """
        config_data = {
            'model': asdict(self.model),
            'data': asdict(self.data),
            'paths': {
                'base_dir': self.paths.base_dir,
                'data_dir': self.paths.data_dir,
                'models_dir': self.paths.models_dir,
                'logs_dir': self.paths.logs_dir,
                'reports_dir': self.paths.reports_dir,
            },
            'logging': asdict(self.logging)
        }
        
        config_path = Path(config_file)
        config_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(config_path, 'w') as f:
            if config_path.suffix == '.json':
                json.dump(config_data, f, indent=2)
            elif config_path.suffix in ['.yml', '.yaml']:
                yaml.dump(config_data, f, default_flow_style=False)
            else:
                raise ValueError(f"Unsupported config file format: {config_path.suffix}")
    
    def create_directories(self) -> None:
        """Create all configured directories."""
        directories = [
            self.paths.data_path,
            self.paths.models_path,
            self.paths.logs_path,
            self.paths.reports_path
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_model_path(self, model_name: str = "customer_segmentation_model.joblib") -> Path:
        """
        Get the full path for a model file.
        
        Args:
            model_name: Name of the model file
            
        Returns:
            Full path to model file
        """
        return self.paths.models_path / model_name
    
    def get_data_path(self, data_name: str) -> Path:
        """
        Get the full path for a data file.
        
        Args:
            data_name: Name of the data file
            
        Returns:
            Full path to data file
        """
        return self.paths.data_path / data_name
    
    def get_report_path(self, report_name: str) -> Path:
        """
        Get the full path for a report file.
        
        Args:
            report_name: Name of the report file
            
        Returns:
            Full path to report file
        """
        return self.paths.reports_path / report_name
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Configuration as dictionary
        """
        return {
            'model': asdict(self.model),
            'data': asdict(self.data),
            'paths': {
                'base_dir': self.paths.base_dir,
                'data_dir': self.paths.data_dir,
                'models_dir': self.paths.models_dir,
                'logs_dir': self.paths.logs_dir,
                'reports_dir': self.paths.reports_dir,
            },
            'logging': asdict(self.logging)
        }