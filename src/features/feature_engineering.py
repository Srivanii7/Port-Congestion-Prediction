"""
Feature Engineering Module for Port Congestion Prediction
Creates lag features, rolling statistics, and time-based features
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import FEATURE_CONFIG

class FeatureEngineer:
    """Engineer features for time series forecasting"""
    
    def __init__(self, config=None):
        self.config = config or FEATURE_CONFIG
    
    def create_lag_features(self, df, column='ships_waiting', lag_steps=None):
        """Create lagged features without data leakage"""
        if lag_steps is None:
            lag_steps = self.config['lag_steps']
        
        df_features = df.copy()
        
        for lag in lag_steps:
            df_features[f'{column}_lag_{lag}'] = df_features[column].shift(lag)
        
        print(f"✓ Created {len(lag_steps)} lag features: {lag_steps}")
        return df_features
    
    def create_rolling_features(self, df, column='ships_waiting', windows=None):
        """Create rolling window statistics"""
        if windows is None:
            windows = self.config['rolling_windows']
        
        df_features = df.copy()
        
        for window in windows:
            # Rolling mean
            df_features[f'{column}_rolling_mean_{window}'] = \
                df_features[column].shift(1).rolling(window=window, min_periods=1).mean()
            
            # Rolling std
            df_features[f'{column}_rolling_std_{window}'] = \
                df_features[column].shift(1).rolling(window=window, min_periods=1).std()
            
            # Rolling min/max
            df_features[f'{column}_rolling_min_{window}'] = \
                df_features[column].shift(1).rolling(window=window, min_periods=1).min()
            
            df_features[f'{column}_rolling_max_{window}'] = \
                df_features[column].shift(1).rolling(window=window, min_periods=1).max()
        
        print(f"✓ Created rolling features for windows: {windows}")
        return df_features
    
    def create_cyclical_time_features(self, df):
        """Encode time features cyclically using sin/cos"""
        df_features = df.copy()
        
        # Hour of day (0-23)
        df_features['hour_sin'] = np.sin(2 * np.pi * df_features['hour'] / 24)
        df_features['hour_cos'] = np.cos(2 * np.pi * df_features['hour'] / 24)
        
        # Day of week (0-6)
        df_features['dow_sin'] = np.sin(2 * np.pi * df_features['day_of_week'] / 7)
        df_features['dow_cos'] = np.cos(2 * np.pi * df_features['day_of_week'] / 7)
        
        # Day of month (1-31)
        df_features['dom_sin'] = np.sin(2 * np.pi * df_features['day_of_month'] / 31)
        df_features['dom_cos'] = np.cos(2 * np.pi * df_features['day_of_month'] / 31)
        
        # Month of year (1-12)
        df_features['month_sin'] = np.sin(2 * np.pi * df_features['month'] / 12)
        df_features['month_cos'] = np.cos(2 * np.pi * df_features['month'] / 12)
        
        print("✓ Created cyclical time features (sin/cos encoding)")
        return df_features
    
    def create_difference_features(self, df, column='ships_waiting', periods=[1, 24]):
        """Create differenced features to capture rate of change"""
        df_features = df.copy()

        for period in periods:
            df_features[f'{column}_diff_{period}'] = (
                df_features[column].shift(1).diff(period)
            )
        
        print(f"✓ Created difference features for periods: {periods}")
        return df_features
    
    def create_interaction_features(self, df):
        """Create interaction features between time and congestion"""
        df_features = df.copy()
        
        # Weekend interaction
        if 'ships_waiting_lag_1' in df_features.columns:
            df_features['weekend_x_lag1'] = \
                df_features['is_weekend'] * df_features['ships_waiting_lag_1']
        
        # Hour of day interaction
        if 'ships_waiting_lag_1' in df_features.columns:
            df_features['hour_x_lag1'] = \
                df_features['hour'] * df_features['ships_waiting_lag_1'] / 24
        
        print("✓ Created interaction features")
        return df_features
    
    def engineer_all_features(self, df, target_column='ships_waiting'):
        """Complete feature engineering pipeline"""
        print(f"\n{'='*60}")
        print("Starting Feature Engineering Pipeline")
        print(f"{'='*60}\n")
        
        df_features = df.copy()
        
        # 1. Lag features
        print("1. Creating lag features...")
        df_features = self.create_lag_features(df_features, target_column)
        
        # 2. Rolling statistics
        print("\n2. Creating rolling window features...")
        df_features = self.create_rolling_features(df_features, target_column)
        
        # 3. Cyclical time encoding
        if self.config['use_cyclical_time']:
            print("\n3. Creating cyclical time features...")
            df_features = self.create_cyclical_time_features(df_features)
        
        # 4. Difference features
        print("\n4. Creating difference features...")
        df_features = self.create_difference_features(df_features, target_column)
        
        # 5. Interaction features
        print("\n5. Creating interaction features...")
        df_features = self.create_interaction_features(df_features)
        
        # Drop rows with NaN (from initial lags)
        initial_length = len(df_features)
        df_features = df_features.dropna()
        dropped = initial_length - len(df_features)
        
        print(f"\n✓ Dropped {dropped} rows with NaN from lag creation")
        print(f"✓ Final dataset: {len(df_features)} rows, {len(df_features.columns)} columns")
        
        print(f"\n{'='*60}")
        print("Feature Engineering Complete!")
        print(f"{'='*60}\n")
        
        return df_features
    
    def get_feature_names(self, df, exclude_cols=None):
        """Get list of feature column names, excluding target and metadata"""
        if exclude_cols is None:
            exclude_cols = ['timestamp', 'ships_waiting', 'ships_in_port', 
                          'avg_waiting_time_hours', 'total_ships']
        
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        return feature_cols

if __name__ == "__main__":
    from config.config import PROCESSED_DATA_DIR
    
    # Load processed data
    input_file = PROCESSED_DATA_DIR / "processed_data.csv"
    
    if not input_file.exists():
        print(f"Error: {input_file} not found. Run preprocessing.py first.")
    else:
        df = pd.read_csv(input_file)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        
        # Engineer features
        engineer = FeatureEngineer()
        df_features = engineer.engineer_all_features(df)
        
        # Save
        output_path = PROCESSED_DATA_DIR / "features_engineered.csv"
        df_features.to_csv(output_path, index=False)
        print(f"✓ Saved engineered features to {output_path}")
        
        # Display feature summary
        feature_cols = engineer.get_feature_names(df_features)
        print(f"\nTotal features created: {len(feature_cols)}")
        print("\nFeature columns:")
        for i, col in enumerate(feature_cols, 1):
            print(f"  {i}. {col}")
