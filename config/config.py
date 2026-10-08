"""
Configuration file for Port Congestion Prediction System
"""
import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Create directories if they don't exist
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Port Configuration
PORT_CONFIG = {
    'name': 'Singapore Port',
    'latitude': 1.2644,
    'longitude': 103.8224,
    'radius_km': 10,  # Port boundary radius
}

# Data Processing Configuration
DATA_CONFIG = {
    'time_interval': '1h',  # Hourly aggregation
    'min_ships_threshold': 0,  # Minimum ships to consider valid data
    'max_ships_threshold': 200,  # Outlier threshold
    'missing_value_strategy': 'forward_fill',  # Options: forward_fill, interpolate, drop
    'outlier_std_threshold': 3,  # Number of std deviations for outlier detection
}

# Feature Engineering Configuration
FEATURE_CONFIG = {
    'lag_steps': [1, 2, 3, 6, 12, 24],  # Hours to look back
    'rolling_windows': [3, 6, 12, 24],  # Hours for rolling statistics
    'use_cyclical_time': True,  # Encode time features cyclically
    'include_weather': False,  # Set to True if weather data available
    'holiday_calendar': 'Singapore',  # Country for holiday detection
}

# Model Configuration
MODEL_CONFIG = {
    'sequence_length': 24,  # Number of time steps to look back (24 hours)
    'prediction_horizon': 1,  # Predict next N hours
    'train_split': 0.7,
    'val_split': 0.15,
    'test_split': 0.15,
    'random_seed': 42,
}

# LSTM Model Architecture
LSTM_CONFIG = {
    'lstm_units': [64, 32],  # Multiple LSTM layers
    'dropout_rate': 0.2,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100,
    'early_stopping_patience': 15,
    'reduce_lr_patience': 7,
}

# Baseline Models Configuration
BASELINE_CONFIG = {
    'naive': True,  # Last value forecast
    'moving_average': {'window': 3},
    'linear_regression': {'lag_features': 5},
}

# Evaluation Metrics
METRICS = ['mae', 'rmse', 'mape', 'r2']

# API Configuration
API_CONFIG = {
    'host': '0.0.0.0',
    'port': 8000,
    'model_version': 'v1',
    'max_sequence_cache': 1000,  # Cache recent data points
}

# Logging Configuration
LOGGING_CONFIG = {
    'level': 'INFO',
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'log_file': OUTPUTS_DIR / 'app.log',
}

# Congestion Levels (for classification/visualization)
CONGESTION_LEVELS = {
    'low': (0, 20),
    'medium': (20, 50),
    'high': (50, 100),
    'critical': (100, float('inf')),
}
