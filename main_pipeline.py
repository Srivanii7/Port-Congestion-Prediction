"""
Main Pipeline for Port Congestion Prediction System
Orchestrates the complete ML pipeline from data generation to model training
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from config.config import *
from src.data_processing.preprocessing import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer
from src.models.baseline_models import BaselineModels, print_baseline_results
from src.models.lstm_model import LSTMCongestionModel, print_training_results, print_evaluation_results
from src.models.evaluation import (compare_models, plot_predictions, plot_error_distribution,
                                   plot_training_history, plot_model_comparison_bars,
                                   analyze_prediction_by_congestion_level)
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import pickle


def main():
    """Run complete ML pipeline"""

    print("\n" + "=" * 80)
    print("PORT CONGESTION PREDICTION - COMPLETE ML PIPELINE")
    print("=" * 80 + "\n")

    # ==================== STEP 1: LOAD SINGAPORE DATA ====================
    print("STEP 1: Loading Singapore Port Authority Data")
    print("-" * 80)

    # Load the complete Singapore processed data
    raw_data_path = RAW_DATA_DIR / "singapore_processed.csv"
    df_raw = pd.read_csv(raw_data_path)
    df_raw['timestamp'] = pd.to_datetime(df_raw['timestamp'])

    print(f"✓ Loaded {len(df_raw):,} records")
    print(f"✓ Features: {len(df_raw.columns)} columns")
    print(f"✓ Date range: {df_raw['timestamp'].min()} to {df_raw['timestamp'].max()}")
    print(f"✓ Source: Singapore Maritime Port Authority (Official)")

    # ==================== STEP 2: DATA PREPROCESSING ====================
    print("\n" + "=" * 80)
    print("STEP 2: Data Preprocessing")
    print("-" * 80)

    preprocessor = DataPreprocessor()
    df_processed = preprocessor.process_pipeline(raw_data_path, save_output=True)

    # ==================== STEP 3: FEATURE ENGINEERING ====================
    print("\n" + "=" * 80)
    print("STEP 3: Feature Engineering")
    print("-" * 80)

    engineer = FeatureEngineer()
    df_features = engineer.engineer_all_features(df_processed)

    # Save engineered features
    features_path = PROCESSED_DATA_DIR / "features_engineered.csv"
    df_features.to_csv(features_path, index=False)
    print(f"✓ Saved to {features_path}")

    # ==================== STEP 4: PREPARE DATA FOR MODELING ====================
    print("\n" + "=" * 80)
    print("STEP 4: Preparing Data for Modeling")
    print("-" * 80)

    target = 'ships_waiting'
    exclude_cols = ['timestamp', target, 'ships_in_port',
                    'avg_waiting_time_hours', 'total_ships',
                    'weather_condition', 'berth_status', 'shift']  # Exclude categorical
    feature_cols = [col for col in df_features.columns if col not in exclude_cols]
    print("\nFEATURES USED FOR TRAINING:")
    for col in feature_cols:
        print(col)

    X = df_features[feature_cols].values
    y = df_features[target].values

    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Number of features: {len(feature_cols)}")

    # ==================== STEP 5: BASELINE MODELS ====================
    print("\n" + "=" * 80)
    print("STEP 5: Training Baseline Models")
    print("-" * 80)

    # Simple train/test split for baselines
    train_size = int(len(df_features) * 0.8)

    X_train_simple = df_features[feature_cols].iloc[:train_size]
    y_train_simple = df_features[target].iloc[:train_size]
    X_test_simple = df_features[feature_cols].iloc[train_size:]
    y_test_simple = df_features[target].iloc[train_size:]

    baseline = BaselineModels()
    baseline_results = baseline.run_all_baselines(
        X_train_simple, y_train_simple, X_test_simple, y_test_simple
    )
    print_baseline_results(baseline_results)

    # Save baseline results
    baseline_results.to_csv(PROCESSED_DATA_DIR / "baseline_results.csv", index=False)

    # ==================== STEP 6: LSTM MODEL ====================
    print("\n" + "=" * 80)
    print("STEP 6: Training LSTM Model")
    print("-" * 80)

    # Create sequences for LSTM
    lstm_model = LSTMCongestionModel()
    seq_length = MODEL_CONFIG['sequence_length']

    X_seq, y_seq = lstm_model.create_sequences(X_scaled, y, seq_length)

    print(f"Sequence shape: {X_seq.shape}")
    print(f"Target shape: {y_seq.shape}")

    # Split data (time-ordered)
    train_size_seq = int(len(X_seq) * MODEL_CONFIG['train_split'])
    val_size_seq = int(len(X_seq) * MODEL_CONFIG['val_split'])

    X_train = X_seq[:train_size_seq]
    y_train = y_seq[:train_size_seq]

    X_val = X_seq[train_size_seq:train_size_seq + val_size_seq]
    y_val = y_seq[train_size_seq:train_size_seq + val_size_seq]

    X_test = X_seq[train_size_seq + val_size_seq:]
    y_test = y_seq[train_size_seq + val_size_seq:]

    print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Train LSTM
    history = lstm_model.train(X_train, y_train, X_val, y_val, model_name='lstm_model')
    print_training_results(history)

    # Save model and scaler
    lstm_model.save_model(MODELS_DIR / "lstm_congestion_model.keras")

    with open(MODELS_DIR / "feature_scaler.pkl", 'wb') as f:
        pickle.dump(scaler, f)
    print("✓ Saved scaler to feature_scaler.pkl")

    # ==================== STEP 7: EVALUATION ====================
    print("\n" + "=" * 80)
    print("STEP 7: Model Evaluation and Comparison")
    print("-" * 80)

    # LSTM evaluation
    lstm_metrics, lstm_predictions = lstm_model.evaluate(X_test, y_test)
    print_evaluation_results(lstm_metrics)

    # Get baseline predictions for comparison (using linear regression)
    baseline_predictions = baseline.predictions.get('linear_regression', None)
    if baseline_predictions is not None:
        # Align with test set
        baseline_predictions = baseline_predictions[-(len(y_test)):]
    else:
        # Use naive as fallback
        baseline_predictions = np.full(len(y_test), y_train_simple.iloc[-1])

    # Compare models
    comparison_df = compare_models(
        baseline_results,
        lstm_metrics,
        save_path=OUTPUTS_DIR / "model_comparison.csv"
    )

    # ==================== STEP 8: VISUALIZATIONS ====================
    print("\n" + "=" * 80)
    print("STEP 8: Generating Visualizations")
    print("-" * 80)

    # Training history plot
    plot_training_history(history, save_path=OUTPUTS_DIR / "training_history.png")

    # Predictions plot
    timestamps = df_features['timestamp'].iloc[train_size + val_size_seq + seq_length:]
    plot_predictions(
        y_test, lstm_predictions, baseline_predictions[:len(y_test)],
        timestamps=timestamps.values,
        save_path=OUTPUTS_DIR / "predictions_comparison.png",
        show_n=200
    )

    # Error distribution
    plot_error_distribution(
        y_test, lstm_predictions, baseline_predictions[:len(y_test)],
        save_path=OUTPUTS_DIR / "error_distribution.png"
    )

    # Model comparison bars
    plot_model_comparison_bars(
        comparison_df,
        save_path=OUTPUTS_DIR / "model_comparison_bars.png"
    )

    # Performance by congestion level
    congestion_analysis = analyze_prediction_by_congestion_level(
        y_test, lstm_predictions, baseline_predictions[:len(y_test)]
    )
    congestion_analysis.to_csv(OUTPUTS_DIR / "congestion_level_analysis.csv", index=False)

    # ==================== PIPELINE COMPLETE ====================
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE! 🎉")
    print("=" * 80)

    print("\nGenerated Outputs:")
    print(f"  📁 Data: {PROCESSED_DATA_DIR}")
    print(f"  🧠 Models: {MODELS_DIR}")
    print(f"  📊 Results: {OUTPUTS_DIR}")

    print("\nNext Steps:")
    print("  1. Review model performance in outputs/")
    print("  2. Start API: python src/api/app.py")
    print("  3. Launch Dashboard: streamlit run src/api/dashboard.py")
    print("  4. Access dashboard at http://localhost:8501")

    print("\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()