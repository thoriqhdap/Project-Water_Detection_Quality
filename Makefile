# ============================================================================
# Water Quality System - Makefile
# ============================================================================

.PHONY: help install test train app docker clean

# Default target
help:
	@echo "Water Quality System - Available Commands"
	@echo "=========================================="
	@echo ""
	@echo "Setup:"
	@echo "  make install     - Install dependencies"
	@echo "  make setup       - Run environment setup"
	@echo ""
	@echo "Data:"
	@echo "  make download    - Download datasets"
	@echo "  make preprocess  - Preprocess all data"
	@echo ""
	@echo "Training:"
	@echo "  make train       - Train all models"
	@echo "  make train-seg   - Train segmentation only"
	@echo "  make train-cls   - Train classification only"
	@echo ""
	@echo "Evaluation:"
	@echo "  make evaluate    - Evaluate all models"
	@echo ""
	@echo "Application:"
	@echo "  make app         - Run Streamlit app"
	@echo ""
	@echo "Testing:"
	@echo "  make test        - Run all tests"
	@echo "  make test-fast   - Run fast tests only"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build   - Build Docker image"
	@echo "  make docker-run     - Run Docker container"
	@echo "  make docker-gpu     - Run with GPU support"
	@echo ""
	@echo "Utilities:"
	@echo "  make clean       - Clean temporary files"
	@echo "  make lint        - Run linting"
	@echo "  make format      - Format code"

# ============================================================================
# Setup
# ============================================================================

install:
	pip install -r requirements.txt
	pip install -r requirements-app.txt

setup:
	python scripts/00_setup_environment.py

# ============================================================================
# Data
# ============================================================================

download:
	python scripts/01_download_data.py --all

preprocess:
	python scripts/02_preprocess_segmentation.py
	python scripts/03_preprocess_classification.py

# ============================================================================
# Training
# ============================================================================

train: train-seg generate-masked train-cls

train-seg:
	python scripts/04_train_segmentation.py

generate-masked:
	python scripts/06_generate_masked_dataset.py

train-cls:
	python scripts/07_train_classification.py

# ============================================================================
# Evaluation
# ============================================================================

evaluate:
	python scripts/05_evaluate_segmentation.py
	python scripts/08_evaluate_classification.py

# ============================================================================
# Application
# ============================================================================

app:
	streamlit run app/main.py

# ============================================================================
# Testing
# ============================================================================

test:
	pytest tests/ -v

test-fast:
	pytest tests/ -v -m "not slow"

test-coverage:
	pytest tests/ -v --cov=src --cov-report=html

# ============================================================================
# Docker
# ============================================================================

docker-build:
	docker build -t water-quality-system -f docker/Dockerfile .

docker-run:
	docker-compose -f docker/docker-compose.yml up

docker-gpu:
	docker-compose -f docker/docker-compose.gpu.yml up

docker-train:
	docker-compose -f docker/docker-compose.yml --profile training up water-quality-train

docker-stop:
	docker-compose -f docker/docker-compose.yml down

# ============================================================================
# Utilities
# ============================================================================

clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name ".pytest_cache" -delete
	find . -type d -name "*.egg-info" -delete
	rm -rf .coverage htmlcov/

lint:
	flake8 src/ scripts/ app/ tests/
	mypy src/

format:
	black src/ scripts/ app/ tests/
	isort src/ scripts/ app/ tests/