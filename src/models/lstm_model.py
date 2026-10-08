"""
LSTM Model for Port Congestion Prediction
Time series forecasting using deep learning
"""
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import LSTM_CONFIG, MODEL_CONFIG, MODELS_DIR

# Set random seeds for reproducibility
np.random.seed(MODEL_CONFIG['random_seed'])
tf.random.set_seed(MODEL_CONFIG['random_seed'])

class LSTMCongestionModel:
    """LSTM model for time series congestion prediction"""
    
    def __init__(self, config=None):
        self.config = config or LSTM_CONFIG
        self.model = None
        self.history = None
        self.scaler_params = {}
    
    def create_sequences(self, data, target, seq_length):
        """
        Create sequences for LSTM training
        
        Args:
            data: Feature array (n_samples, n_features)
            target: Target array (n_samples,)
            seq_length: Number of time steps in each sequence
        
        Returns:
            X: Sequences of shape (n_samples - seq_length, seq_length, n_features)
            y: Targets of shape (n_samples - seq_length,)
        """
        X, y = [], []
        
        for i in range(len(data) - seq_length):
            X.append(data[i:i + seq_length])
            y.append(target[i + seq_length])
        
        return np.array(X), np.array(y)
    
    def build_model(self, input_shape):
        """Build LSTM model architecture"""
        model = keras.Sequential([
            # Input layer
            layers.Input(shape=input_shape),
            
            # First LSTM layer
            layers.LSTM(
                self.config['lstm_units'][0],
                return_sequences=True if len(self.config['lstm_units']) > 1 else False,
                activation='tanh'
            ),
            layers.Dropout(self.config['dropout_rate']),
            
            # Second LSTM layer (if configured)
            layers.LSTM(
                self.config['lstm_units'][1],
                return_sequences=False,
                activation='tanh'
            ) if len(self.config['lstm_units']) > 1 else layers.Lambda(lambda x: x),
            layers.Dropout(self.config['dropout_rate']),
            
            # Dense layers
            layers.Dense(32, activation='relu'),
            layers.Dropout(self.config['dropout_rate'] / 2),
            
            layers.Dense(16, activation='relu'),
            
            # Output layer
            layers.Dense(1)
        ])
        
        # Compile model
        optimizer = keras.optimizers.Adam(learning_rate=self.config['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )
        
        self.model = model
        return model
    
    def get_callbacks(self, model_path):
        """Configure training callbacks"""
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=self.config['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=self.config['reduce_lr_patience'],
                min_lr=1e-6,
                verbose=1
            ),
            ModelCheckpoint(
                filepath=str(model_path),
                monitor='val_loss',
                save_best_only=True,
                save_weights_only=True,
                verbose=1

            )
        ]
        
        return callbacks
    
    def train(self, X_train, y_train, X_val, y_val, model_name='lstm_model'):
        """Train the LSTM model"""
        print(f"\n{'='*60}")
        print("Training LSTM Model")
        print(f"{'='*60}\n")
        
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print(f"Input shape: {X_train.shape}")
        
        # Build model if not exists
        if self.model is None:
            input_shape = (X_train.shape[1], X_train.shape[2])
            self.build_model(input_shape)
        
        print(f"\nModel Architecture:")
        self.model.summary()
        
        # Set up callbacks
        model_path = MODELS_DIR / f"{model_name}.keras"
        callbacks = self.get_callbacks(model_path)
        
        # Train model
        print(f"\nStarting training...")
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['epochs'],
            batch_size=self.config['batch_size'],
            callbacks=callbacks,
            verbose=1
        )
        
        print(f"\n{'='*60}")
        print("Training Complete!")
        print(f"{'='*60}\n")
        
        return self.history
    
    def predict(self, X):
        """Make predictions"""
        if self.model is None:
            raise ValueError("Model not trained or loaded")
        
        return self.model.predict(X, verbose=0).flatten()
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        
        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        
        # MAPE
        mask = y_test != 0
        mape = np.mean(np.abs((y_test[mask] - predictions[mask]) / y_test[mask])) * 100 if mask.any() else np.inf
        
        r2 = r2_score(y_test, predictions)
        
        metrics = {
            'MAE': mae,
            'RMSE': rmse,
            'MAPE': mape,
            'R2': r2
        }
        
        return metrics, predictions
    
    def save_model(self, filepath):
        """Save model to file"""
        if self.model is None:
            raise ValueError("No model to save")
        
        self.model.save(filepath)
        print(f"✓ Model saved to {filepath}")
    
    def load_model(self, filepath):
        """Load model from file"""
        self.model = keras.models.load_model(filepath)
        print(f"✓ Model loaded from {filepath}")
        return self.model

def print_training_results(history):
    """Print training history summary"""
    print("\n" + "="*60)
    print("TRAINING RESULTS")
    print("="*60)
    
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    final_train_mae = history.history['mae'][-1]
    final_val_mae = history.history['val_mae'][-1]
    
    print(f"Final Training Loss: {final_train_loss:.4f}")
    print(f"Final Validation Loss: {final_val_loss:.4f}")
    print(f"Final Training MAE: {final_train_mae:.4f}")
    print(f"Final Validation MAE: {final_val_mae:.4f}")
    
    best_epoch = np.argmin(history.history['val_loss']) + 1
    best_val_loss = np.min(history.history['val_loss'])
    
    print(f"\nBest Epoch: {best_epoch}")
    print(f"Best Validation Loss: {best_val_loss:.4f}")
    print("="*60)

def print_evaluation_results(metrics):
    """Print evaluation metrics"""
    print("\n" + "="*60)
    print("LSTM MODEL EVALUATION")
    print("="*60)
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
    print("="*60)

if __name__ == "__main__":
    from config.config import PROCESSED_DATA_DIR
    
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
        
        X = df[feature_cols].values
        y = df[target].values
        
        # Normalize features
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Create LSTM model
        lstm_model = LSTMCongestionModel()
        
        # Create sequences
        seq_length = MODEL_CONFIG['sequence_length']
        X_seq, y_seq = lstm_model.create_sequences(X_scaled, y, seq_length)
        
        print(f"Sequence shape: {X_seq.shape}")
        print(f"Target shape: {y_seq.shape}")
        
        # Split data (time-ordered)
        train_size = int(len(X_seq) * MODEL_CONFIG['train_split'])
        val_size = int(len(X_seq) * MODEL_CONFIG['val_split'])
        
        X_train = X_seq[:train_size]
        y_train = y_seq[:train_size]
        
        X_val = X_seq[train_size:train_size + val_size]
        y_val = y_seq[train_size:train_size + val_size]
        
        X_test = X_seq[train_size + val_size:]
        y_test = y_seq[train_size + val_size:]
        
        # Train model
        history = lstm_model.train(X_train, y_train, X_val, y_val)
        print_training_results(history)
        
        # Evaluate
        metrics, predictions = lstm_model.evaluate(X_test, y_test)
        print_evaluation_results(metrics)
        
        # Save model
        MODEL_PATH = Path("models/lstm_congestion_model.h5")
        
        # Save scaler
        with open(MODELS_DIR / "feature_scaler.pkl", 'wb') as f:
            pickle.dump(scaler, f)
        print("✓ Scaler saved to feature_scaler.pkl")
