# Customer Segmentation Project Makefile
# Provides common development commands

.PHONY: help install install-dev clean test test-cov lint format check-format type-check security docs build clean-build

# Default target
help:
	@echo "Customer Segmentation Project"
	@echo "============================="
	@echo ""
	@echo "Available commands:"
	@echo "  install      Install package in production mode"
	@echo "  install-dev  Install package in development mode with all dependencies"
	@echo "  clean        Clean up temporary files and caches"
	@echo "  test         Run tests"
	@echo "  test-cov     Run tests with coverage report"
	@echo "  lint         Run all linting checks"
	@echo "  format       Format code with black and isort"
	@echo "  check-format Check if code is properly formatted"
	@echo "  type-check   Run type checking with mypy"
	@echo "  security     Run security checks with bandit"
	@echo "  docs         Build documentation"
	@echo "  build        Build package distributions"
	@echo "  clean-build  Clean build artifacts"
	@echo "  demo         Run the customer segmentation demo"
	@echo "  train        Train a new model"
	@echo "  predict      Make predictions with trained model"

# Installation targets
install:
	pip install -e .

install-dev:
	pip install -e .[dev,docs,jupyter,api]

# Cleaning targets
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type f -name ".coverage" -delete
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +

clean-build: clean
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info/

# Testing targets
test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=customer_segmentation --cov-report=html --cov-report=term

test-integration:
	pytest tests/integration/ -v

test-unit:
	pytest tests/unit/ -v

# Code quality targets
format:
	black src/ tests/ scripts/
	isort src/ tests/ scripts/

check-format:
	black --check src/ tests/ scripts/
	isort --check-only src/ tests/ scripts/

lint: check-format type-check security
	flake8 src/ tests/ scripts/

type-check:
	mypy src/customer_segmentation/

security:
	bandit -r src/customer_segmentation/ -c pyproject.toml

# Documentation targets
docs:
	@echo "Building documentation..."
	@echo "Note: Add mkdocs build command here when docs are set up"

# Build targets
build: clean-build
	python -m build

# Application targets
demo:
	customer-segment demo

train:
	customer-segment train-model

predict:
	customer-segment predict

info:
	customer-segment info

# Development workflow targets
dev-setup:
	python scripts/setup.py

pre-commit-install:
	pre-commit install

pre-commit-run:
	pre-commit run --all-files

# CI/CD simulation
ci: lint test-cov security
	@echo "All CI checks passed!"

# Quick development cycle
dev: format lint test
	@echo "Development cycle complete!"

# Release preparation
release-check: clean-build build test-cov lint security
	@echo "Release checks complete!"
	@echo "Ready for release!"

# Environment management
venv:
	python3 -m venv venv
	@echo "Virtual environment created. Activate with:"
	@echo "  source venv/bin/activate  # Linux/Mac"
	@echo "  venv\\Scripts\\activate     # Windows"

requirements:
	pip-compile pyproject.toml --output-file requirements.txt
	pip-compile pyproject.toml --extra dev --output-file requirements.dev.txt

# Monitoring and profiling
profile:
	python -m cProfile -o profile_output.prof scripts/benchmark.py

benchmark:
	python scripts/benchmark.py

# Data and model management
generate-data:
	customer-segment train-model --samples 10000 --save-data data/synthetic_customers.csv

clean-models:
	rm -rf models/*.joblib
	rm -rf models/*.pkl

clean-data:
	rm -rf data/*.csv
	rm -rf data/*.json

# Docker targets (for future use)
docker-build:
	docker build -t customer-segmentation .

docker-run:
	docker run -it --rm customer-segmentation

# Help for specific targets
help-install:
	@echo "Installation targets:"
	@echo "  install     - Install package for production use"
	@echo "  install-dev - Install with development dependencies"

help-test:
	@echo "Testing targets:"
	@echo "  test           - Run all tests"
	@echo "  test-cov       - Run tests with coverage"
	@echo "  test-unit      - Run only unit tests"
	@echo "  test-integration - Run only integration tests"

help-quality:
	@echo "Code quality targets:"
	@echo "  format      - Format code with black and isort"
	@echo "  check-format - Check code formatting"
	@echo "  lint        - Run all linting checks"
	@echo "  type-check  - Run type checking"
	@echo "  security    - Run security checks"