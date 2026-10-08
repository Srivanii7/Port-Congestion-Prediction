#!/bin/bash

# Quick Start Script for Port Congestion ML Project
# This script runs the complete pipeline and starts the services

echo "=========================================="
echo "Port Congestion ML - Quick Start"
echo "=========================================="
echo ""

# Check Python version
echo "Checking Python version..."
python --version

echo ""
echo "Step 1: Installing dependencies..."
pip install -r requirements.txt -q

echo ""
echo "Step 2: Running complete ML pipeline..."
echo "This will:"
echo "  - Generate synthetic data"
echo "  - Preprocess and engineer features"
echo "  - Train baseline and LSTM models"
echo "  - Generate evaluation metrics and plots"
echo ""
python main_pipeline.py

echo ""
echo "=========================================="
echo "Pipeline Complete!"
echo "=========================================="
echo ""
echo "Generated outputs:"
echo "  📁 data/processed/     - Processed datasets"
echo "  🧠 models/             - Trained models"
echo "  📊 outputs/            - Metrics and visualizations"
echo ""
echo "To start the services:"
echo "  1. API:       python src/api/app.py"
echo "  2. Dashboard: streamlit run src/api/dashboard.py"
echo ""
echo "Would you like to start the dashboard? (y/n)"
read -r response

if [[ "$response" =~ ^[Yy]$ ]]; then
    echo "Starting Streamlit dashboard..."
    streamlit run src/api/dashboard.py
else
    echo "You can start the dashboard later with:"
    echo "  streamlit run src/api/dashboard.py"
fi
