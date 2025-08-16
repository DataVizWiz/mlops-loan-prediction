# Customer Segmentation with Logistic Regression

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

A comprehensive, production-ready Python package for customer segmentation using machine learning. This project provides a complete pipeline from data generation to model deployment, with professional tooling and best practices.

## 🎯 Features

- **Multi-class Customer Segmentation**: Classifies customers into 6 distinct business segments
- **Synthetic Data Generation**: Creates realistic customer datasets for testing and development
- **Complete ML Pipeline**: Data preprocessing, feature engineering, model training, and evaluation
- **Production-Ready**: Clean, modular code with proper error handling and validation
- **CLI Interface**: Rich command-line tools for training, prediction, and analysis
- **Comprehensive Testing**: Unit and integration tests with high coverage
- **Modern Python Packaging**: Uses pyproject.toml with proper dependency management
- **Development Tools**: Pre-commit hooks, linting, formatting, and type checking

## 📊 Customer Segments

The model identifies 6 customer segments based on behavioral patterns:

1. **High Value** - Premium customers with high income and spending patterns
2. **Loyal** - Long-term customers with consistent purchase behavior  
3. **At Risk** - Customers showing signs of churn or declining engagement
4. **Price Sensitive** - Budget-conscious customers who respond to promotions
5. **New** - Recently acquired customers requiring onboarding
6. **Regular** - Standard customers with moderate engagement levels

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### Installation

#### Option 1: Automated Setup (Recommended)
```bash
# Clone the repository
git clone <repository-url>
cd customer-segmentation

# Run the automated setup script
python scripts/setup.py
```

#### Option 2: Manual Setup
```bash
# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install the package in development mode
pip install -e .[dev]

# Install pre-commit hooks
pre-commit install
```

### Basic Usage

#### Command Line Interface

```bash
# Run a complete demonstration
customer-segment demo

# Train a new model
customer-segment train-model --samples 5000

# Make predictions
customer-segment predict --interactive

# Get model information
customer-segment info
```

#### Python API

```python
from customer_segmentation import CustomerSegmentationModel, DataGenerator

# Generate synthetic data
data_gen = DataGenerator(random_state=42)
data = data_gen.generate_customer_data(n_samples=1000)

# Train model
model = CustomerSegmentationModel(random_state=42)
X, y = model.preprocess_data(data)
results = model.train_model(X, y)

print(f"Model Accuracy: {results['test_accuracy']:.3f}")

# Make predictions
new_customer = {
    'age': 35, 'income': 75000, 'spending_score': 80,
    'annual_purchases': 25, 'years_as_customer': 2,
    'website_visits_per_month': 12, 'customer_service_calls': 1,
    'avg_order_value': 120, 'days_since_last_purchase': 15,
    'preferred_channel': 'Online', 'region': 'North'
}

segment, probabilities = model.predict_segment(new_customer)
print(f"Predicted Segment: {segment}")
```

## 🏗️ Project Structure

```
customer-segmentation/
├── src/
│   └── customer_segmentation/
│       ├── __init__.py           # Package initialization
│       ├── core/                 # Core ML components
│       │   ├── model.py          # Main segmentation model
│       │   └── predictor.py      # Prediction interface
│       ├── data/                 # Data management
│       │   └── generator.py      # Synthetic data generation
│       ├── utils/                # Utilities
│       │   ├── config.py         # Configuration management
│       │   └── visualization.py  # Plotting utilities
│       ├── cli/                  # Command-line interface
│       │   └── main.py           # CLI implementation
│       └── api/                  # API endpoints (future)
├── tests/                        # Test suite
│   ├── unit/                     # Unit tests
│   ├── integration/              # Integration tests
│   └── conftest.py               # Pytest configuration
├── scripts/                      # Development scripts
│   └── setup.py                  # Environment setup
├── docs/                         # Documentation
├── notebooks/                    # Jupyter notebooks
├── pyproject.toml                # Project configuration
├── Makefile                      # Development commands
├── .pre-commit-config.yaml       # Pre-commit hooks
└── README.md                     # This file
```

## 📈 Model Performance

The logistic regression model achieves:
- **Training Accuracy**: ~85-90%
- **Test Accuracy**: ~85-88%
- **Multi-class Classification**: One-vs-Rest approach
- **Feature Engineering**: Automated preprocessing and scaling
- **Cross-validation**: Stratified train/test splits

## 🔧 Development

### Available Commands

```bash
# Development workflow
make help              # Show all available commands
make install-dev       # Install development dependencies
make test              # Run test suite
make lint              # Run code quality checks
make format            # Format code with black/isort
make dev               # Complete development cycle

# Model operations
make demo              # Run demonstration
make train             # Train new model
make predict           # Make predictions

# Code quality
make test-cov          # Test with coverage report
make type-check        # Type checking with mypy
make security          # Security checks with bandit

# Build and release
make build             # Build package
make clean             # Clean temporary files
```

### Configuration

The project supports multiple configuration methods:

#### Environment Variables
```bash
export CS_RANDOM_STATE=42
export CS_N_SAMPLES=5000
export CS_LOG_LEVEL=INFO
```

#### Configuration Files
```yaml
# config.yaml
model:
  random_state: 42
  test_size: 0.2
  max_iter: 1000

data:
  n_samples: 5000
  validation_split: 0.1

paths:
  data_dir: 'data'
  models_dir: 'models'
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=customer_segmentation --cov-report=html

# Run specific test types
pytest tests/unit/          # Unit tests only
pytest tests/integration/   # Integration tests only
pytest -m "not slow"        # Skip slow tests
```

## 📊 Data Features

The model uses the following customer attributes:

**Numerical Features:**
- Age (18-80 years)
- Annual Income ($20K-$200K)
- Spending Score (1-100)
- Annual Purchases (1-50)
- Years as Customer (0-20)
- Website Visits per Month
- Customer Service Calls
- Average Order Value
- Days Since Last Purchase

**Categorical Features:**
- Preferred Channel (Online, Store, Mobile)
- Region (North, South, East, West)

## 💡 Business Applications

### Marketing Strategies
- **High Value**: VIP programs, exclusive offers, dedicated support
- **Loyal**: Loyalty rewards, referral programs, beta testing
- **At Risk**: Win-back campaigns, satisfaction surveys, retention offers
- **Price Sensitive**: Value marketing, promotions, bundle deals
- **New**: Onboarding sequences, welcome offers, education
- **Regular**: Engagement campaigns, upselling, cross-selling

### Implementation Ideas
- Real-time customer scoring
- Automated marketing triggers
- Customer lifecycle management
- Churn prediction and prevention
- Personalized recommendations

## 📋 Dependencies

### Core Dependencies
- `numpy>=1.21.0` - Numerical computations
- `pandas>=1.3.0` - Data manipulation
- `scikit-learn>=1.0.0` - Machine learning
- `matplotlib>=3.5.0` - Plotting
- `seaborn>=0.11.0` - Statistical visualization
- `click>=8.0.0` - CLI framework
- `rich>=12.0.0` - Rich terminal output
- `pydantic>=1.10.0` - Data validation

### Development Dependencies
- `pytest>=7.0.0` - Testing framework
- `black>=22.0.0` - Code formatting
- `isort>=5.10.0` - Import sorting
- `mypy>=0.950` - Type checking
- `flake8>=4.0.0` - Linting
- `bandit>=1.7.0` - Security checking
- `pre-commit>=2.17.0` - Git hooks

## 🤝 Contributing

1. **Fork the repository**
2. **Create a feature branch**: `git checkout -b feature/amazing-feature`
3. **Install development dependencies**: `make install-dev`
4. **Make your changes and add tests**
5. **Run the test suite**: `make test`
6. **Check code quality**: `make lint`
7. **Commit your changes**: `git commit -m 'Add amazing feature'`
8. **Push to the branch**: `git push origin feature/amazing-feature`
9. **Open a Pull Request**

### Development Guidelines

- Follow [PEP 8](https://pep8.org/) style guidelines
- Write comprehensive tests for new features
- Add type hints to all functions
- Update documentation for API changes
- Use conventional commit messages

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🔗 Links

- **Documentation**: [Project Docs](docs/)
- **Issues**: [GitHub Issues](https://github.com/yourusername/customer-segmentation/issues)
- **PyPI Package**: [Coming Soon]
- **Docker Hub**: [Coming Soon]

## 🆘 Support

If you encounter any issues or have questions:

1. Check the [documentation](docs/)
2. Search [existing issues](https://github.com/yourusername/customer-segmentation/issues)
3. Create a [new issue](https://github.com/yourusername/customer-segmentation/issues/new)
4. Join our [discussions](https://github.com/yourusername/customer-segmentation/discussions)

## 🙏 Acknowledgments

- [scikit-learn](https://scikit-learn.org/) for machine learning algorithms
- [Click](https://click.palletsprojects.com/) for the CLI framework
- [Rich](https://rich.readthedocs.io/) for beautiful terminal output
- [pytest](https://pytest.org/) for the testing framework

---

**Built with ❤️ for better customer insights**