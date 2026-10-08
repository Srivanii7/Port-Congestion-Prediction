# 🚢 Real-Time Port Congestion Prediction Using Machine Learning

A complete machine learning system that predicts port congestion in real-time using LSTM neural networks, featuring a REST API and interactive dashboard.

## 📋 Project Overview

This project implements an end-to-end ML pipeline for predicting port congestion, helping port operators and shipping companies optimize their operations and reduce delays.

### Key Features

- ✅ **Data Processing Pipeline**: Automated data cleaning, validation, and aggregation
- ✅ **Advanced Feature Engineering**: Lag features, rolling statistics, cyclical time encoding
- ✅ **Baseline Models**: Naive, Moving Average, Seasonal Naive, Linear Regression
- ✅ **LSTM Deep Learning**: Time-series forecasting with sequence modeling
- ✅ **Model Comparison**: Comprehensive evaluation and visualization
- ✅ **REST API**: Real-time prediction endpoints
- ✅ **Interactive Dashboard**: Streamlit-based visualization with live updates

## 🏗️ Project Structure

```
port_congestion_ml/
├── config/
│   └── config.py                 # Central configuration
├── data/
│   ├── raw/                      # Raw AIS data
│   └── processed/                # Processed datasets
├── models/                       # Trained models
├── src/
│   ├── data_processing/
│   │   ├── generate_data.py      # Synthetic data generation
│   │   └── preprocessing.py      # Data cleaning & validation
│   ├── features/
│   │   └── feature_engineering.py # Feature creation
│   ├── models/
│   │   ├── baseline_models.py    # Simple forecasting models
│   │   ├── lstm_model.py         # LSTM neural network
│   │   └── evaluation.py         # Model comparison & viz
│   └── api/
│       ├── app.py                # Flask REST API
│       └── dashboard.py          # Streamlit dashboard
├── outputs/                      # Results, plots, metrics
├── main_pipeline.py              # Main orchestration script
└── requirements.txt              # Dependencies
```

## 🚀 Quick Start

### 1. Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
# Run entire ML pipeline (data generation → training → evaluation)
python main_pipeline.py
```

This will:
- Generate synthetic AIS data (2 years of hourly data)
- Preprocess and clean the data
- Engineer features
- Train baseline models
- Train LSTM model
- Generate evaluation metrics and visualizations
- Save models and results

### 3. Start the API

```bash
# In terminal 1
python src/api/app.py
```

API will be available at `http://localhost:8000`

### 4. Launch Dashboard

```bash
# In terminal 2
streamlit run src/api/dashboard.py
```

Dashboard will open at `http://localhost:8501`

## 📊 Pipeline Stages

### Stage 1: Data Generation
- Creates synthetic AIS-like data with realistic patterns
- Simulates daily, weekly, monthly, and seasonal cycles
- Includes random congestion events
- Adds external features (weather, holidays)

### Stage 2: Data Preprocessing
- Handles missing values (forward-fill, interpolation, or drop)
- Detects and caps outliers
- Validates data quality and consistency
- Aggregates to hourly intervals

### Stage 3: Feature Engineering
- **Lag Features**: Previous congestion values (1h, 2h, 3h, 6h, 12h, 24h)
- **Rolling Statistics**: Moving averages, std, min, max (3h, 6h, 12h, 24h windows)
- **Cyclical Time Features**: Sin/cos encoding of hour, day, week, month
- **Difference Features**: Rate of change (1h, 24h periods)
- **Interaction Features**: Weekend×lag, Hour×lag

### Stage 4: Baseline Models
- **Naive Forecast**: Last known value
- **Moving Average**: 3-hour window
- **Seasonal Naive**: Same time from previous day (24h cycle)
- **Linear Regression**: Using lag features

### Stage 5: LSTM Model
- **Architecture**: 2-layer LSTM (64→32 units) with dropout
- **Input**: 24-hour sequences of multi-dimensional features
- **Output**: Next hour congestion prediction
- **Regularization**: Dropout (0.2), early stopping, learning rate reduction
- **Optimization**: Adam optimizer, MSE loss

### Stage 6: Evaluation
- Metrics: MAE, RMSE, MAPE, R²
- Visualization: Predictions, errors, training curves
- Comparison: LSTM vs all baselines
- Analysis: Performance by congestion level

## 🔧 Configuration

Edit `config/config.py` to customize:

```python
# Data processing
DATA_CONFIG = {
    'time_interval': '1h',           # Aggregation interval
    'missing_value_strategy': 'forward_fill',
    'outlier_std_threshold': 3,
}

# Model architecture
LSTM_CONFIG = {
    'lstm_units': [64, 32],          # LSTM layer sizes
    'dropout_rate': 0.2,
    'learning_rate': 0.001,
    'batch_size': 32,
    'epochs': 100,
}

# Prediction settings
MODEL_CONFIG = {
    'sequence_length': 24,           # Hours of history
    'prediction_horizon': 1,         # Hours to predict
}
```

## 🌐 API Endpoints

### Health Check
```bash
GET /health
```

### Current Status
```bash
GET /current_status
```
Returns current port congestion status

### Single Prediction
```bash
POST /predict
{
  "sequence": [25, 28, 30, ...],    # Recent congestion values
  "features": {...}                 # Current features
}
```

### Batch Prediction
```bash
POST /predict_batch
{
  "sequence": [25, 28, 30, ...],
  "horizon": 6                      # Predict next 6 hours
}
```

### Historical Data
```bash
GET /historical?hours=48
```
Returns historical congestion for visualization

## 📈 Expected Results

Based on synthetic data, typical performance:

| Model | MAE | RMSE | MAPE | R² |
|-------|-----|------|------|-----|
| Naive | ~8.5 | ~11.2 | ~25% | 0.65 |
| Moving Avg | ~7.8 | ~10.5 | ~22% | 0.70 |
| Linear Reg | ~6.2 | ~8.8 | ~18% | 0.78 |
| **LSTM** | **~4.5** | **~6.5** | **~13%** | **0.87** |

LSTM shows **~27% improvement** over best baseline on MAE.

## 🎯 Use Cases

1. **Port Operations**
   - Predict congestion 6-24 hours ahead
   - Optimize berth allocation
   - Plan tugboat and pilot assignments

2. **Shipping Companies**
   - Adjust arrival times to avoid congestion
   - Minimize waiting costs
   - Improve schedule reliability

3. **Supply Chain Planning**
   - Anticipate delivery delays
   - Optimize inventory buffers
   - Coordinate multimodal transport

## 🔍 Key Insights

### Model Performance
- LSTM significantly outperforms statistical baselines
- Best improvement during high congestion periods
- Captures daily and weekly patterns effectively
- Handles irregular events (holidays, storms) better

### Feature Importance
- Lag features (1h, 24h) are most critical
- Time-of-day has strong signal (business hours)
- Weekend indicator is significant
- Rolling statistics improve robustness

### Congestion Patterns
- Peak congestion: 10 AM - 4 PM local time
- Higher on weekdays vs weekends (30% more)
- Month-end spikes due to shipping schedules
- Holiday periods show distinct patterns

## 🛠️ Extending the System

### Add Real AIS Data
Replace `generate_data.py` with actual AIS data:
```python
from src.data_processing.preprocessing import DataPreprocessor

preprocessor = DataPreprocessor()
df = preprocessor.load_data('your_ais_data.csv')
# ... continue pipeline
```

### Add Weather Integration
1. Fetch weather API data
2. Add to feature engineering:
```python
df['wind_speed'] = fetch_wind_speed(timestamps)
df['precipitation'] = fetch_precipitation(timestamps)
```

### Deploy to Production
```bash
# Using Docker
docker build -t port-congestion .
docker run -p 8000:8000 port-congestion

# Or deploy to cloud
# AWS, GCP, Azure - compatible with any platform
```

## 📚 References

- [AIS Data Format](https://en.wikipedia.org/wiki/Automatic_identification_system)
- [Port Congestion Metrics](https://www.kpler.com/blog/port-congestion-guide)
- [LSTM for Time Series](https://www.mathworks.com/help/deeplearning/ug/time-series-forecasting-using-deep-learning.html)

## 📝 License

This project is for educational and demonstration purposes.

## 👥 Contributing

Contributions welcome! Areas for improvement:
- Real-time AIS data integration
- Additional ML models (GRU, Transformer)
- Multi-port support
- Advanced anomaly detection
- Integration with port management systems

## 🆘 Support

For issues or questions:
1. Check existing documentation
2. Review code comments
3. Examine output logs in `outputs/`

---

**Built with ❤️ for port operations optimization**
