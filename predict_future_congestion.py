"""
Future Port Congestion Prediction System with Simulated Current Data
Simulates realistic "current" conditions for demonstration
Updated to support 3, 5, and 7 day forecasts
"""
import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from tensorflow import keras
import matplotlib.pyplot as plt
from datetime import datetime, timedelta

# Paths
MODEL_PATH = Path("models/lstm_congestion_model.keras")
SCALER_PATH = Path("models/feature_scaler.pkl")
DATA_PATH = Path("data/processed/features_engineered.csv")


class CongestionPredictor:
    """Port Congestion Prediction System with Simulated Current Data"""

    def __init__(self):
        """Initialize predictor with model and scaler"""
        print("\n" + "=" * 80)
        print("PORT TRAFFIC FORECASTING SYSTEM")
        print("=" * 80)
        print()

        print("Loading trained LSTM model...")
        self.model = keras.models.load_model(MODEL_PATH)

        with open(SCALER_PATH, 'rb') as f:
            self.scaler = pickle.load(f)

        print("✓ Model loaded successfully")

        # Load historical data for patterns
        print("Loading historical data patterns...")
        self.df = pd.read_csv(DATA_PATH)
        self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
        print(f"✓ Loaded {len(self.df):,} historical records for pattern reference")

        # Feature columns
        self.exclude_cols = ['timestamp', 'ships_waiting', 'ships_in_port',
                             'avg_waiting_time_hours', 'total_ships',
                             'weather_condition', 'berth_status', 'shift']
        self.feature_cols = [col for col in self.df.columns if col not in self.exclude_cols]

        print(f"✓ Using {len(self.feature_cols)} features for prediction")
        print()

    def simulate_current_conditions(self, scenario='normal'):
        """
        Simulate realistic current conditions for demonstration

        Args:
            scenario: 'normal', 'peak', 'weekend', 'monsoon'

        Returns:
            DataFrame with simulated last 24 hours
        """
        print("=" * 80)
        print("SIMULATING CURRENT CONDITIONS")
        print("=" * 80)
        print()

        if scenario == 'normal':
            print("📊 Scenario: NORMAL OPERATIONS")
            print("   - Moderate congestion (~10-15 ships)")
            print("   - Good weather conditions")
            print("   - Weekday, business hours")
            suitable_periods = self.df[
                (self.df['ships_waiting'] >= 10) &
                (self.df['ships_waiting'] <= 15)
                ]

        elif scenario == 'peak':
            print("⚠️  Scenario: PEAK CONGESTION")
            print("   - High congestion (~20-25 ships)")
            print("   - Busy port operations")
            print("   - Weekday peak hours")
            suitable_periods = self.df[
                (self.df['ships_waiting'] >= 18) &
                (self.df['ships_waiting'] <= 25)
                ]

        elif scenario == 'weekend':
            print("🌴 Scenario: WEEKEND LOW ACTIVITY")
            print("   - Low congestion (~5-8 ships)")
            print("   - Reduced operations")
            print("   - Weekend")
            suitable_periods = self.df[
                (self.df['ships_waiting'] >= 5) &
                (self.df['ships_waiting'] <= 10)
                ]

        elif scenario == 'monsoon':
            print("🌧️  Scenario: MONSOON WEATHER")
            print("   - Moderate-high congestion (~15-20 ships)")
            print("   - Poor weather conditions")
            print("   - Operations affected by weather")
            suitable_periods = self.df[self.df['ships_waiting'] >= 15]

        else:
            print("📊 Scenario: CUSTOM (using recent historical pattern)")
            suitable_periods = self.df

        # Select a random 24-hour period from suitable data
        if len(suitable_periods) >= 24:
            start_idx = np.random.choice(len(suitable_periods) - 24)
            template = suitable_periods.iloc[start_idx:start_idx + 24].copy()
        else:
            # Fallback to last 24 hours
            template = self.df.iloc[-24:].copy()

        # Update timestamps to current date/time
        now = datetime.now()
        current_hour = now.replace(minute=0, second=0, microsecond=0)

        # Create timestamps for last 24 hours
        new_timestamps = [current_hour - timedelta(hours=23 - i) for i in range(24)]
        template['timestamp'] = new_timestamps

        # Reset index
        template = template.reset_index(drop=True)

        print()
        print(f"✓ Simulated data from: {template['timestamp'].iloc[0]}")
        print(f"  to: {template['timestamp'].iloc[-1]}")
        print(f"  Current congestion: {template['ships_waiting'].iloc[-1]:.2f} ships")
        print()

        return template

    def prepare_sequence(self, data, seq_length=24):
        """Prepare data sequence for LSTM"""
        X = data[self.feature_cols].values
        X_scaled = self.scaler.transform(X)

        if len(X_scaled) < seq_length:
            raise ValueError(f"Need at least {seq_length} hours of data")

        sequence = X_scaled[-seq_length:]
        return sequence.reshape(1, seq_length, -1)

    def predict_next_hour(self, recent_data):
        """Predict congestion for next hour"""
        X_seq = self.prepare_sequence(recent_data)
        prediction = self.model.predict(X_seq, verbose=0)
        return float(prediction[0][0])

    def predict_future_hours(self, recent_data, hours_ahead=72):
        """
        Predict congestion for next N hours

        Args:
            recent_data: DataFrame with last 24 hours (simulated or real)
            hours_ahead: Number of hours to predict

        Returns:
            DataFrame with timestamps and predictions
        """
        days = hours_ahead // 24
        print("=" * 80)
        print(f"PREDICTING NEXT {days} DAYS ({hours_ahead} HOURS)")
        print("=" * 80)
        print()

        current_data = recent_data.copy()
        current_timestamp = current_data['timestamp'].iloc[-1]

        predictions = []
        timestamps = []

        for i in range(hours_ahead):
            # Predict next hour
            pred = self.predict_next_hour(current_data)
            next_timestamp = current_timestamp + timedelta(hours=i + 1)

            predictions.append(pred)
            timestamps.append(next_timestamp)

            # Progress indicator (show every 24 hours = 1 day)
            if (i + 1) % 24 == 0:
                day_num = (i + 1) // 24
                print(f"  ✓ Completed Day {day_num}/{days}")
            elif i == hours_ahead - 1:
                print(f"  ✓ Prediction complete!")

            # Update data window for next iteration
            if i < hours_ahead - 1:
                new_row = current_data.iloc[-1:].copy()
                new_row['timestamp'] = next_timestamp
                new_row['ships_waiting'] = pred

                # Update time-based features if they exist
                if 'hour' in new_row.columns:
                    new_row['hour'] = next_timestamp.hour
                if 'day_of_week' in new_row.columns:
                    new_row['day_of_week'] = next_timestamp.dayofweek
                if 'is_weekend' in new_row.columns:
                    new_row['is_weekend'] = 1 if next_timestamp.dayofweek >= 5 else 0

                current_data = pd.concat([current_data, new_row]).tail(24)

        print()

        # Create results DataFrame
        results = pd.DataFrame({
            'timestamp': timestamps,
            'predicted_ships': predictions
        })

        return results

    def get_congestion_level(self, ships):
        """Classify congestion level"""
        if ships < 10:
            return 'Low', '🟢'
        elif ships < 20:
            return 'Medium', '🟡'
        elif ships < 30:
            return 'High', '🟠'
        else:
            return 'Critical', '🔴'

    def display_predictions(self, current_data, predictions, days):
        """Display predictions in formatted table"""
        print("=" * 80)
        print("PREDICTION RESULTS")
        print("=" * 80)
        print()

        # Current state
        current_ships = current_data['ships_waiting'].iloc[-1]
        current_time = current_data['timestamp'].iloc[-1]
        level, emoji = self.get_congestion_level(current_ships)

        print(f"📍 CURRENT STATE")
        print(f"   Time: {current_time}")
        print(f"   Congestion: {current_ships:.2f} ships")
        print(f"   Level: {emoji} {level}")
        print()

        print(f"🔮 FUTURE PREDICTIONS ({days} DAYS)")
        print()
        print("Time                | Ships | Level      | Change from Current")
        print("-" * 80)

        # Show daily summary (one entry per day at noon)
        for day in range(days):
            # Get predictions for this day (24-hour block)
            day_start = day * 24
            day_end = min((day + 1) * 24, len(predictions))
            day_predictions = predictions.iloc[day_start:day_end]

            # Get noon prediction (12th hour of the day) or middle of available hours
            noon_idx = min(12, len(day_predictions) - 1)
            row = day_predictions.iloc[noon_idx]

            pred = row['predicted_ships']
            time_str = row['timestamp'].strftime('%Y-%m-%d %H:%M')
            level, emoji = self.get_congestion_level(pred)

            change = pred - current_ships
            change_str = f"+{change:.2f}" if change > 0 else f"{change:.2f}"
            change_pct = (change / current_ships * 100) if current_ships > 0 else 0

            # Calculate daily stats
            day_avg = day_predictions['predicted_ships'].mean()
            day_max = day_predictions['predicted_ships'].max()
            day_min = day_predictions['predicted_ships'].min()

            print(f"\nDay {day + 1} - {row['timestamp'].strftime('%A, %B %d, %Y')}")
            print(f"{time_str} | {pred:5.2f} | {emoji} {level:8} | {change_str:>7} ({change_pct:+.1f}%)")
            print(f"         Daily: Avg={day_avg:.2f} | Min={day_min:.2f} | Max={day_max:.2f}")

        print()
        print("=" * 80)

    def generate_alerts(self, predictions, days, threshold_high=20, threshold_critical=30):
        """Generate alerts for concerning predictions"""
        print()
        print("=" * 80)
        print("⚠️  CONGESTION ALERTS")
        print("=" * 80)
        print()

        alerts = []

        for idx, row in predictions.iterrows():
            pred = row['predicted_ships']
            time = row['timestamp']

            if pred >= threshold_critical:
                alerts.append({
                    'time': time,
                    'ships': pred,
                    'level': 'CRITICAL',
                    'emoji': '🔴',
                    'action': 'Immediate action required - allocate extra resources'
                })
            elif pred >= threshold_high:
                alerts.append({
                    'time': time,
                    'ships': pred,
                    'level': 'HIGH',
                    'emoji': '🟠',
                    'action': 'Monitor closely - prepare additional capacity'
                })

        if alerts:
            print(f"Found {len(alerts)} alerts over {days} days:")
            print()

            # Group alerts by day
            alerts_by_day = {}
            for alert in alerts:
                day = alert['time'].date()
                if day not in alerts_by_day:
                    alerts_by_day[day] = []
                alerts_by_day[day].append(alert)

            for day, day_alerts in sorted(alerts_by_day.items()):  # Show all days
                print(f"📅 {day.strftime('%A, %B %d, %Y')} - {len(day_alerts)} alerts")
                for alert in day_alerts:  # Show all alerts for the day
                    print(
                        f"   {alert['emoji']} {alert['level']}: {alert['time'].strftime('%H:%M')} - {alert['ships']:.1f} ships")
                print()
        else:
            print("✅ No high congestion alerts")
            print(f"   Port operations expected to remain normal for next {days} days")
            print()

        print("=" * 80)

        return alerts

    def plot_predictions(self, current_data, predictions, days, save_path='prediction_forecast.png'):
        """Create visualization of predictions"""
        plt.figure(figsize=(18, 8))

        # Plot simulated current data (last 24 hours)
        plt.plot(current_data['timestamp'], current_data['ships_waiting'],
                 label='Simulated Current Data (Last 24h)', color='blue', linewidth=2.5, marker='o', markersize=4)

        # Plot predictions
        plt.plot(predictions['timestamp'], predictions['predicted_ships'],
                 label=f'Predicted Future Congestion ({days} Days)', color='red', linestyle='--', linewidth=2.5,
                 marker='s', markersize=3, markevery=12)  # Mark every 12 hours

        # Add congestion level zones
        plt.axhline(y=10, color='green', linestyle=':', alpha=0.5, linewidth=2, label='Low threshold (10 ships)')
        plt.axhline(y=20, color='orange', linestyle=':', alpha=0.5, linewidth=2, label='High threshold (20 ships)')
        plt.axhline(y=30, color='red', linestyle=':', alpha=0.5, linewidth=2, label='Critical threshold (30 ships)')

        # Shade congestion zones
        plt.fill_between(predictions['timestamp'], 0, 10, alpha=0.1, color='green')
        plt.fill_between(predictions['timestamp'], 10, 20, alpha=0.1, color='yellow')
        plt.fill_between(predictions['timestamp'], 20, 30, alpha=0.1, color='orange')
        plt.fill_between(predictions['timestamp'], 30, 50, alpha=0.1, color='red')

        # Mark current time
        current_time = current_data['timestamp'].iloc[-1]
        plt.axvline(x=current_time, color='black', linestyle='-', linewidth=2.5, alpha=0.7, label='Current Time')

        # Add day markers
        for day in range(1, days + 1):
            day_time = current_time + timedelta(days=day)
            plt.axvline(x=day_time, color='gray', linestyle=':', linewidth=1, alpha=0.4)
            plt.text(day_time, plt.ylim()[1] * 0.95, f'Day {day}',
                     rotation=0, ha='center', fontsize=9, alpha=0.6)

        plt.xlabel('Time', fontsize=14, fontweight='bold')
        plt.ylabel('Ships Waiting', fontsize=14, fontweight='bold')
        plt.title(f'Port Traffic Forecasting: Current + {days}-Day Forecast',
                  fontsize=16, fontweight='bold', pad=20)
        plt.legend(loc='upper left', fontsize=10, framealpha=0.9)
        plt.grid(True, alpha=0.3, linestyle='--')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()

        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✓ Prediction chart saved to: {save_path}")
        plt.close()

    def save_predictions(self, predictions, days, filename=None):
        """Save predictions to CSV"""
        if filename is None:
            filename = f'predictions_next_{days}_days.csv'

        # Round predictions to 2 decimal places for cleaner output
        predictions_clean = predictions.copy()
        predictions_clean['predicted_ships'] = predictions_clean['predicted_ships'].round(2)

        predictions_clean.to_csv(filename, index=False)
        print(f"✓ Predictions saved to: {filename}")


def main():
    """Main prediction workflow with simulated data"""
    print("\n" + "=" * 80)
    print("🚢 PORT TRAFFIC FORECASTING SYSTEM 🚢")
    print("=" * 80)
    print()

    # Initialize predictor
    predictor = CongestionPredictor()

    # Select scenario
    print("=" * 80)
    print("SELECT SIMULATION SCENARIO")
    print("=" * 80)
    print()
    print("1. 📊 Normal Operations (10-15 ships, good weather)")
    print("2. ⚠️  Peak Congestion (20-25 ships, busy operations)")
    print("3. 🌴 Weekend Low Activity (5-8 ships, reduced operations)")
    print("4. 🌧️  Monsoon Weather (15-20 ships, weather-affected)")
    print()

    scenario_choice = input("Enter scenario (1-4) or press Enter for Normal [1]: ").strip()

    scenario_map = {
        '1': 'normal',
        '2': 'peak',
        '3': 'weekend',
        '4': 'monsoon',
        '': 'normal'
    }

    scenario = scenario_map.get(scenario_choice, 'normal')

    # Simulate current conditions
    current_data = predictor.simulate_current_conditions(scenario)

    # Select prediction horizon (NOW IN DAYS)
    print()
    print("=" * 80)
    print("SELECT PREDICTION HORIZON")
    print("=" * 80)
    print()
    print("1. 📅 3 Days (72 hours)")
    print("2. 📅 5 Days (120 hours)")
    print("3. 📅 7 Days (168 hours)")
    print()

    horizon_choice = input("Enter choice (1-3) or press Enter for 3 days [1]: ").strip()

    # Map choice to days and hours
    horizon_map = {
        '1': (3, 72),
        '2': (5, 120),
        '3': (7, 168),
        '': (3, 72)
    }

    days, hours_ahead = horizon_map.get(horizon_choice, (3, 72))

    # Make predictions
    predictions = predictor.predict_future_hours(current_data, hours_ahead)

    # Display results
    predictor.display_predictions(current_data, predictions, days)

    # Generate alerts
    alerts = predictor.generate_alerts(predictions, days)

    # Create visualization
    predictor.plot_predictions(current_data, predictions, days)

    # Save predictions
    predictor.save_predictions(predictions, days)

    # Summary statistics
    print()
    print("=" * 80)
    print("📊 PREDICTION SUMMARY STATISTICS")
    print("=" * 80)
    print()
    print(f"Prediction horizon: {days} days ({hours_ahead} hours)")
    print(f"Current congestion: {current_data['ships_waiting'].iloc[-1]:.2f} ships")
    print(f"Average predicted: {predictions['predicted_ships'].mean():.2f} ships")
    print(f"Minimum predicted: {predictions['predicted_ships'].min():.2f} ships")
    print(f"Maximum predicted: {predictions['predicted_ships'].max():.2f} ships")
    print(f"Standard deviation: {predictions['predicted_ships'].std():.2f} ships")

    # Daily breakdown
    print()
    print("Daily Breakdown:")
    for day in range(days):
        day_start = day * 24
        day_end = min((day + 1) * 24, len(predictions))
        day_data = predictions.iloc[day_start:day_end]

        print(f"   Day {day + 1}: Avg={day_data['predicted_ships'].mean():.2f}, "
              f"Max={day_data['predicted_ships'].max():.2f}, "
              f"Min={day_data['predicted_ships'].min():.2f}")

    # Trend analysis
    first_pred = predictions['predicted_ships'].iloc[0]
    last_pred = predictions['predicted_ships'].iloc[-1]
    trend = last_pred - first_pred

    print()
    print("Overall Trend Analysis:")
    if trend > 2:
        print(f"   📈 INCREASING trend (+{trend:.2f} ships over {days} days)")
        print(f"   ⚠️  Congestion expected to worsen")
    elif trend < -2:
        print(f"   📉 DECREASING trend ({trend:.2f} ships over {days} days)")
        print(f"   ✅ Congestion expected to improve")
    else:
        print(f"   ➡️  STABLE trend ({trend:+.2f} ships over {days} days)")
        print(f"   ℹ️  Congestion expected to remain steady")

    print()
    print("=" * 80)
    print()
    print("✅ PREDICTION COMPLETE!")
    print()
    print("Generated files:")
    print(f"   📄 predictions_next_{days}_days.csv")
    print(f"   📊 prediction_forecast.png")
    print()
    print("=" * 80)


if __name__ == "__main__":
    main()
