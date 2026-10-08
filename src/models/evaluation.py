"""
Model Comparison and Evaluation
Compare LSTM against baselines and generate visualizations
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from config.config import OUTPUTS_DIR

def compare_models(baseline_results, lstm_metrics, save_path=None):
    """Compare baseline and LSTM model results"""
    
    # Combine results
    lstm_df = pd.DataFrame([{
        'model': 'LSTM',
        'MAE': lstm_metrics['MAE'],
        'RMSE': lstm_metrics['RMSE'],
        'MAPE': lstm_metrics['MAPE'],
        'R2': lstm_metrics['R2']
    }])
    
    all_results = pd.concat([baseline_results, lstm_df], ignore_index=True)
    
    # Sort by MAE
    all_results = all_results.sort_values('MAE')
    
    print("\n" + "="*70)
    print("MODEL COMPARISON RESULTS")
    print("="*70)
    print(all_results.to_string(index=False))
    print("\n" + "="*70)
    
    # Calculate improvements
    best_baseline_mae = baseline_results['MAE'].min()
    lstm_mae = lstm_metrics['MAE']
    improvement = ((best_baseline_mae - lstm_mae) / best_baseline_mae) * 100
    
    print(f"\nLSTM Improvement over Best Baseline:")
    print(f"  MAE Improvement: {improvement:.2f}%")
    print(f"  Best Baseline MAE: {best_baseline_mae:.4f}")
    print(f"  LSTM MAE: {lstm_mae:.4f}")
    print("="*70)
    
    if save_path:
        all_results.to_csv(save_path, index=False)
        print(f"\n✓ Saved comparison to {save_path}")
    
    return all_results

def plot_predictions(y_true, y_pred_lstm, y_pred_baseline, 
                     timestamps=None, save_path=None, show_n=200):
    """Plot actual vs predicted values"""
    
    # Limit to last N points for clarity
    if len(y_true) > show_n:
        y_true = y_true[-show_n:]
        y_pred_lstm = y_pred_lstm[-show_n:]
        y_pred_baseline = y_pred_baseline[-show_n:]
        if timestamps is not None:
            timestamps = timestamps[-show_n:]
    
    fig, ax = plt.subplots(figsize=(15, 6))
    
    x = np.arange(len(y_true))
    
    if timestamps is not None:
        x = timestamps
        ax.plot(x, y_true, label='Actual', linewidth=2, alpha=0.7)
        ax.plot(x, y_pred_lstm, label='LSTM Prediction', linewidth=2, alpha=0.7)
        ax.plot(x, y_pred_baseline, label='Baseline', linewidth=2, alpha=0.7, linestyle='--')
    else:
        ax.plot(x, y_true, label='Actual', linewidth=2, alpha=0.7)
        ax.plot(x, y_pred_lstm, label='LSTM Prediction', linewidth=2, alpha=0.7)
        ax.plot(x, y_pred_baseline, label='Baseline', linewidth=2, alpha=0.7, linestyle='--')
    
    ax.set_xlabel('Time', fontsize=12)
    ax.set_ylabel('Ships Waiting', fontsize=12)
    ax.set_title('Port Congestion: Actual vs Predicted', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved prediction plot to {save_path}")
    
    plt.close()

def plot_error_distribution(y_true, y_pred_lstm, y_pred_baseline, save_path=None):
    """Plot error distribution comparison"""
    
    errors_lstm = y_true - y_pred_lstm
    errors_baseline = y_true - y_pred_baseline
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Error histograms
    axes[0].hist(errors_baseline, bins=50, alpha=0.6, label='Baseline', color='orange')
    axes[0].hist(errors_lstm, bins=50, alpha=0.6, label='LSTM', color='blue')
    axes[0].axvline(0, color='red', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Prediction Error', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Error Distribution', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Absolute errors
    abs_errors_lstm = np.abs(errors_lstm)
    abs_errors_baseline = np.abs(errors_baseline)
    
    x = np.arange(len(abs_errors_lstm))
    axes[1].scatter(x, abs_errors_baseline, alpha=0.4, s=10, label='Baseline', color='orange')
    axes[1].scatter(x, abs_errors_lstm, alpha=0.4, s=10, label='LSTM', color='blue')
    axes[1].set_xlabel('Sample Index', fontsize=12)
    axes[1].set_ylabel('Absolute Error', fontsize=12)
    axes[1].set_title('Absolute Prediction Errors', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved error distribution plot to {save_path}")
    
    plt.close()

def plot_training_history(history, save_path=None):
    """Plot training and validation loss"""
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss', linewidth=2)
    axes[0].plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0].set_title('Model Loss During Training', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(history.history['mae'], label='Training MAE', linewidth=2)
    axes[1].plot(history.history['val_mae'], label='Validation MAE', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('MAE', fontsize=12)
    axes[1].set_title('Model MAE During Training', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved training history plot to {save_path}")
    
    plt.close()

def plot_model_comparison_bars(comparison_df, save_path=None):
    """Bar chart comparing model metrics"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    metrics = ['MAE', 'RMSE', 'MAPE', 'R2']
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        # Sort by metric value (ascending for errors, descending for R2)
        df_sorted = comparison_df.sort_values(metric, ascending=(metric != 'R2'))
        
        bars = ax.barh(df_sorted['model'], df_sorted[metric], color=colors[idx], alpha=0.7)
        
        # Highlight LSTM
        lstm_idx = df_sorted[df_sorted['model'] == 'LSTM'].index[0]
        bars[list(df_sorted.index).index(lstm_idx)].set_color('#9b59b6')
        bars[list(df_sorted.index).index(lstm_idx)].set_alpha(1.0)
        
        ax.set_xlabel(metric, fontsize=12)
        ax.set_title(f'Model Comparison: {metric}', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved model comparison bars to {save_path}")
    
    plt.close()

def analyze_prediction_by_congestion_level(y_true, y_pred_lstm, y_pred_baseline):
    """Analyze model performance at different congestion levels"""
    
    # Define congestion levels
    low_mask = y_true < 20
    medium_mask = (y_true >= 20) & (y_true < 50)
    high_mask = (y_true >= 50) & (y_true < 100)
    critical_mask = y_true >= 100
    
    results = []
    
    for level, mask in [('Low', low_mask), ('Medium', medium_mask), 
                        ('High', high_mask), ('Critical', critical_mask)]:
        if mask.sum() > 0:
            lstm_mae = np.mean(np.abs(y_true[mask] - y_pred_lstm[mask]))
            baseline_mae = np.mean(np.abs(y_true[mask] - y_pred_baseline[mask]))
            
            results.append({
                'Congestion Level': level,
                'Count': mask.sum(),
                'LSTM MAE': lstm_mae,
                'Baseline MAE': baseline_mae,
                'Improvement %': ((baseline_mae - lstm_mae) / baseline_mae) * 100
            })
    
    results_df = pd.DataFrame(results)
    
    print("\n" + "="*70)
    print("PERFORMANCE BY CONGESTION LEVEL")
    print("="*70)
    print(results_df.to_string(index=False))
    print("="*70)
    
    return results_df

if __name__ == "__main__":
    print("This module provides evaluation and comparison utilities.")
    print("Import and use the functions in your main evaluation script.")
