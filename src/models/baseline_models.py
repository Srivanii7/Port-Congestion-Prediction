"""
Baseline Models for Port Congestion Prediction
Simple forecasting models to compare against LSTM
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

class BaselineModels:
    """Collection of baseline forecasting models"""
    
    def __init__(self):
        self.models = {}
        self.predictions = {}
    
    def naive_forecast(self, y_train, y_test):
        """Naive forecast: use last known value"""
        # For each test point, predict the last training value
        last_value = y_train.iloc[-1] if isinstance(y_train, pd.Series) else y_train[-1]
        predictions = np.full(len(y_test), last_value)
        
        self.predictions['naive'] = predictions
        return predictions
    
    def moving_average_forecast(self, y_train, y_test, window=3):
        """Moving average forecast"""
        predictions = []
        
        # Start with training data
        history = list(y_train)
        
        for i in range(len(y_test)):
            # Calculate moving average of last 'window' values
            recent_values = history[-window:]
            prediction = np.mean(recent_values)
            predictions.append(prediction)
            
            # Add actual value to history for next prediction
            actual = y_test.iloc[i] if isinstance(y_test, pd.Series) else y_test[i]
            history.append(actual)
        
        self.predictions['moving_average'] = np.array(predictions)
        return np.array(predictions)
    
    def linear_regression_forecast(self, X_train, y_train, X_test, y_test):
        """Linear regression using lag features"""
        model = LinearRegression()
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        
        self.models['linear_regression'] = model
        self.predictions['linear_regression'] = predictions
        return predictions
    
    def seasonal_naive_forecast(self, y_train, y_test, season_length=24):
        """Seasonal naive: use value from same time last period"""
        predictions = []
        
        for i in range(len(y_test)):
            # Look back 'season_length' periods
            if i < season_length:
                # Not enough history, use last value
                idx = len(y_train) - season_length + i
                if idx >= 0:
                    prediction = y_train.iloc[idx] if isinstance(y_train, pd.Series) else y_train[idx]
                else:
                    prediction = y_train.iloc[-1] if isinstance(y_train, pd.Series) else y_train[-1]
            else:
                prediction = y_test.iloc[i - season_length] if isinstance(y_test, pd.Series) else y_test[i - season_length]
            
            predictions.append(prediction)
        
        self.predictions['seasonal_naive'] = np.array(predictions)
        return np.array(predictions)
    
    def evaluate_model(self, y_true, y_pred, model_name):
        """Calculate evaluation metrics"""
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        
        # MAPE (avoid division by zero)
        mask = y_true != 0
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.any() else np.inf
        
        r2 = r2_score(y_true, y_pred)
        
        return {
            'model': model_name,
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'R2': r2
        }
    
    def run_all_baselines(self, X_train, y_train, X_test, y_test):
        """Run all baseline models and return results"""
        results = []
        
        print("Running Baseline Models...")
        print("="*60)
        
        # 1. Naive forecast
        print("\n1. Naive Forecast (last value)...")
        pred_naive = self.naive_forecast(y_train, y_test)
        results.append(self.evaluate_model(y_test, pred_naive, 'Naive'))
        
        # 2. Moving Average
        print("2. Moving Average Forecast (window=3)...")
        pred_ma = self.moving_average_forecast(y_train, y_test, window=3)
        results.append(self.evaluate_model(y_test, pred_ma, 'Moving Average'))
        
        # 3. Seasonal Naive
        print("3. Seasonal Naive Forecast (24h period)...")
        pred_seasonal = self.seasonal_naive_forecast(y_train, y_test, season_length=24)
        results.append(self.evaluate_model(y_test, pred_seasonal, 'Seasonal Naive'))
        
        # 4. Linear Regression
        print("4. Linear Regression...")
        pred_lr = self.linear_regression_forecast(X_train, y_train, X_test, y_test)
        results.append(self.evaluate_model(y_test, pred_lr, 'Linear Regression'))
        
        print("\n" + "="*60)
        print("Baseline Models Complete!")
        print("="*60)
        
        return pd.DataFrame(results)

def print_baseline_results(results_df):
    """Pretty print baseline results"""
    print("\n" + "="*60)
    print("BASELINE MODEL RESULTS")
    print("="*60)
    print(results_df.to_string(index=False))
    print("\nBest Model by MAE:", results_df.loc[results_df['MAE'].idxmin(), 'model'])
    print("Best Model by RMSE:", results_df.loc[results_df['RMSE'].idxmin(), 'model'])
    print("="*60)

if __name__ == "__main__":
    from pathlib import Path
    import sys
    sys.path.append(str(Path(__file__).parent.parent.parent))
    from config.config import PROCESSED_DATA_DIR, MODEL_CONFIG
    
    # Load feature engineered data
    input_file = PROCESSED_DATA_DIR / "features_engineered.csv"
    
    if not input_file.exists():
        print(f"Error: {input_file} not found. Run feature_engineering.py first.")
    else:
        df = pd.read_csv(input_file)
        
        # Prepare data
        target = 'ships_waiting'
        exclude_cols = ['timestamp', target, 'ships_in_port', 
                       'avg_waiting_time_hours', 'total_ships']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        
        # Simple train/test split (time-ordered)
        train_size = int(len(df) * 0.8)
        
        X_train = df[feature_cols].iloc[:train_size]
        y_train = df[target].iloc[:train_size]
        X_test = df[feature_cols].iloc[train_size:]
        y_test = df[target].iloc[train_size:]
        
        print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
        
        # Run baselines
        baseline = BaselineModels()
        results = baseline.run_all_baselines(X_train, y_train, X_test, y_test)
        
        # Print results
        print_baseline_results(results)
        
        # Save results
        output_path = PROCESSED_DATA_DIR / "baseline_results.csv"
        results.to_csv(output_path, index=False)
        print(f"\n✓ Saved results to {output_path}")
