#!/usr/bin/env python3
"""
Development Environment Setup Script

This script sets up the development environment for the customer segmentation project.
"""

import subprocess
import sys
import os
from pathlib import Path


def run_command(command, check=True):
    """Run a shell command and handle errors."""
    print(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, check=check, capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        return result.returncode == 0
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")
        if e.stderr:
            print(f"Error output: {e.stderr}")
        return False


def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        return False
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} is compatible")
    return True


def setup_virtual_environment():
    """Set up virtual environment."""
    print("\n📦 Setting up virtual environment...")
    
    if Path("venv").exists():
        print("Virtual environment already exists")
        return True
    
    if not run_command("python3 -m venv venv"):
        print("❌ Failed to create virtual environment")
        return False
    
    print("✅ Virtual environment created")
    return True


def install_dependencies():
    """Install project dependencies."""
    print("\n📚 Installing dependencies...")
    
    # Activate virtual environment and install packages
    if os.name == 'nt':  # Windows
        activate_cmd = "venv\\Scripts\\activate"
        pip_cmd = "venv\\Scripts\\pip"
    else:  # Unix-like
        activate_cmd = "source venv/bin/activate"
        pip_cmd = "venv/bin/pip"
    
    # Install main dependencies
    if not run_command(f"{pip_cmd} install --upgrade pip"):
        print("❌ Failed to upgrade pip")
        return False
    
    if not run_command(f"{pip_cmd} install -e ."):
        print("❌ Failed to install project in development mode")
        return False
    
    # Install development dependencies
    if not run_command(f"{pip_cmd} install -e .[dev]"):
        print("❌ Failed to install development dependencies")
        return False
    
    print("✅ Dependencies installed")
    return True


def setup_pre_commit():
    """Set up pre-commit hooks."""
    print("\n🔧 Setting up pre-commit hooks...")
    
    # Check if pre-commit is available
    if os.name == 'nt':
        precommit_cmd = "venv\\Scripts\\pre-commit"
    else:
        precommit_cmd = "venv/bin/pre-commit"
    
    if not run_command(f"{precommit_cmd} install"):
        print("❌ Failed to install pre-commit hooks")
        return False
    
    print("✅ Pre-commit hooks installed")
    return True


def create_directories():
    """Create necessary project directories."""
    print("\n📁 Creating project directories...")
    
    directories = [
        "data",
        "models", 
        "logs",
        "reports",
        "notebooks",
        "scripts"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"Created: {directory}/")
    
    print("✅ Project directories created")
    return True


def create_env_file():
    """Create example environment file."""
    print("\n🔐 Creating example environment file...")
    
    env_content = """# Customer Segmentation Environment Variables
# Copy this file to .env and modify as needed

# Model Configuration
CS_RANDOM_STATE=42
CS_TEST_SIZE=0.2
CS_MAX_ITER=1000

# Data Configuration  
CS_N_SAMPLES=5000
CS_VALIDATION_SPLIT=0.1

# Path Configuration
CS_BASE_DIR=.
CS_DATA_DIR=data
CS_MODELS_DIR=models

# Logging Configuration
CS_LOG_LEVEL=INFO
"""
    
    env_file = Path(".env.example")
    env_file.write_text(env_content)
    
    print("✅ Created .env.example file")
    return True


def create_config_files():
    """Create example configuration files."""
    print("\n⚙️ Creating configuration files...")
    
    # Create example config.yaml
    config_content = """# Customer Segmentation Configuration
model:
  random_state: 42
  test_size: 0.2
  max_iter: 1000
  multi_class: 'ovr'
  solver: 'lbfgs'

data:
  n_samples: 5000
  validation_split: 0.1
  categorical_features:
    - preferred_channel
    - region
  numerical_features:
    - age
    - income
    - spending_score
    - annual_purchases
    - years_as_customer
    - website_visits_per_month
    - customer_service_calls
    - avg_order_value
    - days_since_last_purchase

paths:
  base_dir: '.'
  data_dir: 'data'
  models_dir: 'models'
  logs_dir: 'logs'
  reports_dir: 'reports'

logging:
  level: 'INFO'
  format: '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
  file_handler: true
  console_handler: true
"""
    
    config_file = Path("config.example.yaml")
    config_file.write_text(config_content)
    
    print("✅ Created config.example.yaml file")
    return True


def run_tests():
    """Run tests to verify setup."""
    print("\n🧪 Running tests to verify setup...")
    
    if os.name == 'nt':
        pytest_cmd = "venv\\Scripts\\pytest"
    else:
        pytest_cmd = "venv/bin/pytest"
    
    if not run_command(f"{pytest_cmd} tests/ -v --tb=short", check=False):
        print("⚠️  Some tests failed - this might be expected for initial setup")
    else:
        print("✅ All tests passed")
    
    return True


def main():
    """Main setup function."""
    print("🚀 Customer Segmentation Project Setup")
    print("=" * 50)
    
    # Check prerequisites
    if not check_python_version():
        sys.exit(1)
    
    # Setup steps
    setup_steps = [
        setup_virtual_environment,
        install_dependencies,
        create_directories,
        create_env_file,
        create_config_files,
        setup_pre_commit,
        run_tests,
    ]
    
    for step in setup_steps:
        if not step():
            print(f"\n❌ Setup failed at step: {step.__name__}")
            sys.exit(1)
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Activate the virtual environment:")
    if os.name == 'nt':
        print("   venv\\Scripts\\activate")
    else:
        print("   source venv/bin/activate")
    print("2. Run the demo: customer-segment demo")
    print("3. Train a model: customer-segment train-model")
    print("4. Start coding! 🎯")


if __name__ == "__main__":
    main()