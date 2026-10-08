"""
Unit Tests for Port Congestion ML System
Tests core functionality of data processing and models
"""
import unittest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from config.config import DATA_CONFIG, FEATURE_CONFIG
from src.data_processing.preprocessing import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer
from src.models.baseline_models import BaselineModels

class TestDataPreprocessing(unittest.TestCase):
    """Test data preprocessing functionality"""
    
    def setUp(self):
        """Create sample data for testing"""
        self.preprocessor = DataPreprocessor()
        
        # Create sample dataframe
        dates = pd.date_range('2024-01-01', periods=100, freq='1H')
        self.df = pd.DataFrame({
            'timestamp': dates,
            'ships_waiting': np.random.randint(10, 50, 100),
            'ships_in_port': np.random.randint(5, 20, 100),
        })
    
    def test_handle_missing_values(self):
        """Test missing value handling"""
        df_with_nan = self.df.copy()
        df_with_nan.loc[5:10, 'ships_waiting'] = np.nan
        
        df_clean = self.preprocessor.handle_missing_values(df_with_nan)
        
        # Should have no missing values after processing
        self.assertEqual(df_clean['ships_waiting'].isna().sum(), 0)
    
    def test_outlier_detection(self):
        """Test outlier detection and capping"""
        df_with_outliers = self.df.copy()
        df_with_outliers.loc[0, 'ships_waiting'] = 1000  # Extreme outlier
        
        df_clean = self.preprocessor.detect_outliers(df_with_outliers)
        
        # Outlier should be capped
        self.assertLess(df_clean.loc[0, 'ships_waiting'], 1000)
    
    def test_validate_data_quality(self):
        """Test data quality validation"""
        result = self.preprocessor.validate_data_quality(self.df)
        
        # Should pass validation for clean data
        self.assertTrue(result)

class TestFeatureEngineering(unittest.TestCase):
    """Test feature engineering functionality"""
    
    def setUp(self):
        """Create sample data"""
        self.engineer = FeatureEngineer()
        
        dates = pd.date_range('2024-01-01', periods=100, freq='1H')
        self.df = pd.DataFrame({
            'timestamp': dates,
            'ships_waiting': np.random.randint(10, 50, 100),
            'hour': dates.hour,
            'day_of_week': dates.dayofweek,
            'day_of_month': dates.day,
            'month': dates.month,
            'is_weekend': (dates.dayofweek >= 5).astype(int),
        })
    
    def test_create_lag_features(self):
        """Test lag feature creation"""
        df_lagged = self.engineer.create_lag_features(self.df)
        
        # Should have lag columns
        self.assertIn('ships_waiting_lag_1', df_lagged.columns)
        self.assertIn('ships_waiting_lag_24', df_lagged.columns)
        
        # Lag 1 should match previous value
        self.assertEqual(
            df_lagged.loc[10, 'ships_waiting_lag_1'],
            df_lagged.loc[9, 'ships_waiting']
        )
    
    def test_create_rolling_features(self):
        """Test rolling window features"""
        df_rolling = self.engineer.create_rolling_features(self.df)
        
        # Should have rolling mean columns
        self.assertIn('ships_waiting_rolling_mean_3', df_rolling.columns)
        self.assertIn('ships_waiting_rolling_std_3', df_rolling.columns)
    
    def test_cyclical_encoding(self):
        """Test cyclical time feature encoding"""
        df_cyclical = self.engineer.create_cyclical_time_features(self.df)
        
        # Should have sin/cos features
        self.assertIn('hour_sin', df_cyclical.columns)
        self.assertIn('hour_cos', df_cyclical.columns)
        
        # Values should be between -1 and 1
        self.assertTrue((df_cyclical['hour_sin'] >= -1).all())
        self.assertTrue((df_cyclical['hour_sin'] <= 1).all())

class TestBaselineModels(unittest.TestCase):
    """Test baseline model functionality"""
    
    def setUp(self):
        """Create sample train/test data"""
        self.baseline = BaselineModels()
        
        # Simple time series
        self.y_train = pd.Series(np.random.randint(20, 40, 80))
        self.y_test = pd.Series(np.random.randint(20, 40, 20))
        
        # Features for linear regression
        self.X_train = pd.DataFrame({
            'lag_1': self.y_train.shift(1).fillna(0),
            'lag_2': self.y_train.shift(2).fillna(0),
        })
        self.X_test = pd.DataFrame({
            'lag_1': self.y_test.shift(1).fillna(self.y_train.iloc[-1]),
            'lag_2': self.y_test.shift(2).fillna(self.y_train.iloc[-2]),
        })
    
    def test_naive_forecast(self):
        """Test naive forecasting"""
        predictions = self.baseline.naive_forecast(self.y_train, self.y_test)
        
        # Should return predictions for all test samples
        self.assertEqual(len(predictions), len(self.y_test))
        
        # All predictions should be the last training value
        self.assertTrue(np.all(predictions == self.y_train.iloc[-1]))
    
    def test_moving_average(self):
        """Test moving average forecast"""
        predictions = self.baseline.moving_average_forecast(
            self.y_train, self.y_test, window=3
        )
        
        # Should return predictions for all test samples
        self.assertEqual(len(predictions), len(self.y_test))
    
    def test_linear_regression(self):
        """Test linear regression forecast"""
        predictions = self.baseline.linear_regression_forecast(
            self.X_train, self.y_train, self.X_test, self.y_test
        )
        
        # Should return predictions for all test samples
        self.assertEqual(len(predictions), len(self.y_test))
    
    def test_evaluate_model(self):
        """Test model evaluation metrics"""
        y_true = np.array([20, 25, 30, 35, 40])
        y_pred = np.array([22, 24, 31, 34, 39])
        
        metrics = self.baseline.evaluate_model(y_true, y_pred, 'test_model')
        
        # Should return all required metrics
        self.assertIn('MAE', metrics)
        self.assertIn('RMSE', metrics)
        self.assertIn('MAPE', metrics)
        self.assertIn('R2', metrics)
        
        # Metrics should be reasonable
        self.assertGreater(metrics['R2'], 0.9)  # Good prediction

class TestDataIntegrity(unittest.TestCase):
    """Test data integrity and consistency"""
    
    def test_config_consistency(self):
        """Test that config values are consistent"""
        # Train + val + test should sum to 1.0
        from config.config import MODEL_CONFIG
        
        total = (MODEL_CONFIG['train_split'] + 
                MODEL_CONFIG['val_split'] + 
                MODEL_CONFIG['test_split'])
        
        self.assertAlmostEqual(total, 1.0, places=5)
    
    def test_feature_config(self):
        """Test feature engineering config"""
        # Lag steps should be reasonable
        self.assertTrue(all(lag > 0 for lag in FEATURE_CONFIG['lag_steps']))
        
        # Rolling windows should be reasonable
        self.assertTrue(all(w > 0 for w in FEATURE_CONFIG['rolling_windows']))

if __name__ == '__main__':
    print("Running Port Congestion ML Tests...")
    print("="*60)
    unittest.main(verbosity=2)
