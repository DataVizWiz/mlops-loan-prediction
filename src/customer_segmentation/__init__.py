"""
Customer Segmentation Package

Advanced customer segmentation using machine learning techniques.
"""

__version__ = "1.0.0"
__author__ = "Your Name"
__email__ = "your.email@domain.com"

from customer_segmentation.core.model import CustomerSegmentationModel
from customer_segmentation.core.predictor import Predictor
from customer_segmentation.data.generator import DataGenerator
from customer_segmentation.utils.config import Config

__all__ = [
    "CustomerSegmentationModel",
    "Predictor", 
    "DataGenerator",
    "Config",
    "__version__",
]