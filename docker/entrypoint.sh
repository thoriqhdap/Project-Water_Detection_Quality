#!/bin/bash
# ============================================================================
# Water Quality System - Docker Entrypoint
# ============================================================================

set -e

# Print banner
echo "=============================================="
echo "  Water Quality Analysis System"
echo "=============================================="
echo ""

# Function to check GPU availability
check_gpu() {
    if command -v nvidia-smi &> /dev/null; then
        echo "GPU Status:"
        nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
        echo ""
    else
        echo "Running in CPU mode"
        echo ""
    fi
}

# Function to run Streamlit app
run_app() {
    echo "Starting Streamlit application..."
    check_gpu
    exec streamlit run app/main.py \
        --server.port=${STREAMLIT_SERVER_PORT:-8501} \
        --server.address=${STREAMLIT_SERVER_ADDRESS:-0.0.0.0} \
        --server.headless=true \
        --browser.gatherUsageStats=false
}

# Function to run training
run_training() {
    echo "Starting training pipeline..."
    check_gpu
    
    # Run segmentation training if checkpoint doesn't exist
    if [ ! -f "checkpoints/segmentation/best_model.pth" ]; then
        echo "Training segmentation model..."
        python scripts/04_train_segmentation.py
    else
        echo "Segmentation model already exists, skipping..."
    fi
    
    # Generate masked dataset
    if [ ! -d "data/processed/classification/masked" ]; then
        echo "Generating masked dataset..."
        python scripts/06_generate_masked_dataset.py
    fi
    
    # Run classification training if checkpoint doesn't exist
    if [ ! -f "checkpoints/classification/best_model.pth" ]; then
        echo "Training classification model..."
        python scripts/07_train_classification.py
    else
        echo "Classification model already exists, skipping..."
    fi
    
    echo "Training complete!"
}

# Function to run inference
run_inference() {
    echo "Running inference..."
    check_gpu
    
    if [ -z "$1" ]; then
        echo "Usage: inference <input_path>"
        exit 1
    fi
    
    python scripts/09_run_inference.py "$@"
}

# Function to run evaluation
run_evaluation() {
    echo "Running evaluation..."
    check_gpu
    
    python scripts/05_evaluate_segmentation.py
    python scripts/08_evaluate_classification.py
    
    echo "Evaluation complete!"
}

# Main command handler
case "$1" in
    app)
        run_app
        ;;
    train)
        run_training
        ;;
    inference)
        shift
        run_inference "$@"
        ;;
    evaluate)
        run_evaluation
        ;;
    bash)
        exec /bin/bash
        ;;
    *)
        echo "Usage: $0 {app|train|inference|evaluate|bash}"
        echo ""
        echo "Commands:"
        echo "  app       - Run Streamlit web application"
        echo "  train     - Run training pipeline"
        echo "  inference - Run inference on images"
        echo "  evaluate  - Run model evaluation"
        echo "  bash      - Open bash shell"
        exit 1
        ;;
esac