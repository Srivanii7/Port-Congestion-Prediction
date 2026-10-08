"""
Data Preprocessing Module for Port Congestion Prediction
Handles data loading, cleaning, and preparation
"""
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import DATA_CONFIG, RAW_DATA_DIR, PROCESSED_DATA_DIR

class DataPreprocessor:
    """Preprocess raw AIS/port data for ML pipeline"""
    
    def __init__(self, config=None):
        self.config = config or DATA_CONFIG
        self.scaler_params = {}
        
    def load_data(self, filepath):
        """Load raw data from CSV"""
        df = pd.read_csv(filepath)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        return df
    
    def handle_missing_values(self, df, target_col='ships_waiting'):
        """Handle missing values based on configuration"""
        strategy = self.config['missing_value_strategy']
        
        df_clean = df.copy()
        missing_count = df_clean[target_col].isna().sum()
        
        if missing_count > 0:
            print(f"Found {missing_count} missing values in {target_col}")
            
            if strategy == 'forward_fill':
                df_clean[target_col] = df_clean[target_col].fillna(method='ffill')
                # Handle any remaining NaN at the start
                df_clean[target_col] = df_clean[target_col].fillna(method='bfill')
                
            elif strategy == 'interpolate':
                df_clean[target_col] = df_clean[target_col].interpolate(method='linear')
                
            elif strategy == 'drop':
                df_clean = df_clean.dropna(subset=[target_col])
                
            print(f"✓ Handled missing values using {strategy}")
        
        return df_clean
    
    def detect_outliers(self, df, column='ships_waiting'):
        """Detect and optionally cap outliers"""
        mean = df[column].mean()
        std = df[column].std()
        threshold = self.config['outlier_std_threshold']
        
        lower_bound = mean - threshold * std
        upper_bound = mean + threshold * std
        
        outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
        n_outliers = outliers.sum()
        
        if n_outliers > 0:
            print(f"Found {n_outliers} outliers in {column}")
            # Cap outliers instead of removing
            df_clean = df.copy()
            df_clean.loc[df_clean[column] > upper_bound, column] = upper_bound
            df_clean.loc[df_clean[column] < lower_bound, column] = lower_bound
            print(f"✓ Capped outliers to [{lower_bound:.2f}, {upper_bound:.2f}]")
            return df_clean
        
        return df
    
    def validate_data_quality(self, df):
        """Validate data quality and consistency"""
        issues = []
        
        # Check for duplicates
        duplicates = df.duplicated(subset=['timestamp']).sum()
        if duplicates > 0:
            issues.append(f"{duplicates} duplicate timestamps found")
        
        # Check time gaps
        df = df.sort_values('timestamp')
        time_diffs = df['timestamp'].diff()
        expected_diff = pd.Timedelta(self.config['time_interval'])
        
        # Allow small tolerance
        irregular_gaps = (time_diffs > expected_diff * 1.5) & (time_diffs.notna())
        if irregular_gaps.any():
            issues.append(f"{irregular_gaps.sum()} irregular time gaps detected")
        
        # Check value ranges
        if (df['ships_waiting'] < 0).any():
            issues.append("Negative values found in ships_waiting")
        
        if issues:
            print("⚠ Data quality issues detected:")
            for issue in issues:
                print(f"  - {issue}")
        else:
            print("✓ Data quality validation passed")
        
        return len(issues) == 0
    
    def aggregate_to_interval(self, df, interval='1h'):
        """Aggregate data to specified time interval"""
        df = df.set_index('timestamp')
        
        # Aggregation rules for different columns
        agg_rules = {
            'ships_waiting': 'mean',
            'ships_in_port': 'mean',
            'avg_waiting_time_hours': 'mean',
            'total_ships': 'mean',
        }
        
        # Only aggregate numeric columns that exist
        agg_rules = {k: v for k, v in agg_rules.items() if k in df.columns}
        
        df_agg = df.resample(interval).agg(agg_rules)
        df_agg = df_agg.reset_index()
        
        # Re-add time features
        df_agg['hour'] = df_agg['timestamp'].dt.hour
        df_agg['day_of_week'] = df_agg['timestamp'].dt.dayofweek
        df_agg['day_of_month'] = df_agg['timestamp'].dt.day
        df_agg['month'] = df_agg['timestamp'].dt.month
        df_agg['is_weekend'] = (df_agg['day_of_week'] >= 5).astype(int)
        
        return df_agg
    
    def normalize_features(self, df, columns, fit=True):
        """Normalize features using min-max scaling"""
        df_norm = df.copy()
        
        for col in columns:
            if col not in df.columns:
                continue
                
            if fit:
                # Store scaling parameters (use training data stats)
                self.scaler_params[col] = {
                    'min': df[col].min(),
                    'max': df[col].max(),
                }
            
            # Apply scaling
            min_val = self.scaler_params[col]['min']
            max_val = self.scaler_params[col]['max']
            
            if max_val - min_val > 0:
                df_norm[col] = (df[col] - min_val) / (max_val - min_val)
            else:
                df_norm[col] = 0
        
        return df_norm
    
    def inverse_normalize(self, values, column):
        """Inverse normalization to get original scale"""
        if column not in self.scaler_params:
            return values
        
        min_val = self.scaler_params[column]['min']
        max_val = self.scaler_params[column]['max']
        
        return values * (max_val - min_val) + min_val
    
    def process_pipeline(self, filepath, save_output=True):
        """Complete preprocessing pipeline"""
        print(f"\n{'='*60}")
        print("Starting Data Preprocessing Pipeline")
        print(f"{'='*60}\n")
        
        # Load data
        print("1. Loading data...")
        df = self.load_data(filepath)
        print(f"✓ Loaded {len(df)} records from {Path(filepath).name}")
        
        # Handle missing values
        print("\n2. Handling missing values...")
        df = self.handle_missing_values(df)
        
        # Detect and handle outliers
        print("\n3. Detecting outliers...")
        df = self.detect_outliers(df, 'ships_waiting')
        
        # Validate data quality
        print("\n4. Validating data quality...")
        self.validate_data_quality(df)
        
        # Aggregate to desired interval if needed
        print(f"\n5. Aggregating to {self.config['time_interval']} intervals...")
        df = self.aggregate_to_interval(df, self.config['time_interval'])
        print(f"✓ Aggregated to {len(df)} intervals")
        
        # Save processed data
        if save_output:
            output_path = PROCESSED_DATA_DIR / "processed_data.csv"
            df.to_csv(output_path, index=False)
            print(f"\n✓ Saved processed data to {output_path}")
        
        print(f"\n{'='*60}")
        print("Preprocessing Complete!")
        print(f"{'='*60}\n")
        
        return df

if __name__ == "__main__":
    # Run preprocessing
    preprocessor = DataPreprocessor()
    input_file = RAW_DATA_DIR / "singapore_processed.csv"
    
    if not input_file.exists():
        print(f"Error: {input_file} not found. Run generate_data.py first.")
    else:
        df_processed = preprocessor.process_pipeline(input_file)
        print("\nProcessed data summary:")
        print(df_processed.describe())
