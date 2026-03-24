#!/bin/bash

# ==============================================================================
# Massive Execution Script: Training and Validation of Multiple Models
# ==============================================================================
# This script iterates over all configuration files in the "config/" folder
# and executes training/validation across all 5 folds using the specified GPU.
# It also aggregates the metrics after each model's 5 folds are complete.

# 1. Main Configuration
GPU_ID=1                 # Selected GPU
NUM_FOLDS=5              # Total number of folds to run
CONFIG_DIR="config"      # Directory containing YAML configurations
VENV_PATH=".venv/bin/activate" # Virtual environment path on Linux

echo "=================================================================="
echo "🚀 Starting Massive Training and Validation Pipeline"
echo "🖥️  Target GPU     : $GPU_ID"
echo "📁 Config Folder : $CONFIG_DIR"
echo "=================================================================="

# 2. Activate Virtual Environment
if [ -f "$VENV_PATH" ]; then
    echo "Activating virtual environment ($VENV_PATH)..."
    source "$VENV_PATH"
else
    echo "⚠️  Warning: Virtual environment not found at $VENV_PATH."
    echo "Make sure to run this script from the project root. Proceeding anyway..."
fi

# 3. Iterate over configuration files
for CONFIG_PATH in "$CONFIG_DIR"/*.yaml; do
    
    CONFIG_NAME=$(basename "$CONFIG_PATH")
    
    # Skip test configurations or temporary files
    if [[ "$CONFIG_NAME" == "test_run.yaml" ]]; then
        echo "⏭️  Skipping test configuration: $CONFIG_NAME"
        continue
    fi

    # Extract the experiment_name from the YAML file
    # Uses grep and awk to extract the string between quotes
    EXP_NAME=$(grep "^experiment_name:" "$CONFIG_PATH" | awk -F': ' '{print $2}' | tr -d '"' | tr -d "'")

    if [ -z "$EXP_NAME" ]; then
        echo "⚠️  Warning: Could not parse experiment_name from $CONFIG_NAME. Skipping..."
        continue
    fi

    echo ""
    echo "------------------------------------------------------------------"
    echo "🧠 STARTING MODEL: $CONFIG_NAME (Experiment: $EXP_NAME)"
    echo "------------------------------------------------------------------"

    # 4. Iterate over each Fold (0 to 4)
    for (( fold=0; fold<$NUM_FOLDS; fold++ )); do
        echo "⏳ Running training & validation for Fold $fold..."
        
        # Execute the main train script
        python train.py --config "$CONFIG_PATH" --fold $fold --gpu $GPU_ID
        
        # Check command success
        EXIT_CODE=$?
        if [ $EXIT_CODE -ne 0 ]; then
            echo "❌ ERROR: Fold $fold execution failed for model $CONFIG_NAME."
            echo "Moving to the next step. Check the logs in the outputs/ directory."
        else
            echo "✅ Fold $fold completed successfully."
        fi
    done
    
    echo "📊 Processing final metrics for $EXP_NAME..."
    # 5. Aggregate metrics using the provided tools
    python tools/aggregate_metrics.py --exp "$EXP_NAME"
    
    if [ $? -eq 0 ]; then
        echo "✅ Metrics aggregation completed successfully for $EXP_NAME."
    else
        echo "❌ ERROR: Metrics aggregation failed for $EXP_NAME."
    fi

    echo "🎉 Finished full pipeline for $CONFIG_NAME."
done

echo ""
echo "=================================================================="
echo "🎯 MASSIVE PIPELINE COMPLETED"
echo "All models have been trained, validated, and metrics aggregated."
echo "=================================================================="
