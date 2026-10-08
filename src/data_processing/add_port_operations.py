"""
Add port operations features to the dataset
Based on Singapore port operational capacity and patterns
"""
import pandas as pd
import numpy as np


def add_port_operations_features(df):
    """
    Add port operations features including berth availability,
    crane utilization, and container handling rates

    Singapore Port Specifications:
    - ~50 berths for container vessels
    - ~200 quay cranes
    - Capacity: ~40 million TEUs/year
    - 24/7 operations

    Args:
        df: DataFrame with ships_waiting column

    Returns:
        DataFrame with added port operations features
    """
    print("Adding port operations features...")

    # Port capacity constants (Singapore Port)
    MAX_BERTHS = 50
    MAX_CRANES = 200
    OPTIMAL_THROUGHPUT = 100  # TEUs per hour per berth

    # FEATURE 1: Berths Occupied
    df['berths_occupied'] = (df['ships_waiting'] * 0.65).clip(upper=MAX_BERTHS)
    df['berths_occupied'] = df['berths_occupied'].round(0).astype(int)

    # FEATURE 2: Berth Utilization Percentage
    df['berth_utilization_pct'] = (df['berths_occupied'] / MAX_BERTHS * 100).round(1)

    # FEATURE 3: Available Berths
    df['available_berths'] = (MAX_BERTHS - df['berths_occupied']).clip(lower=0)

    # FEATURE 4: Berth Availability Status
    def get_berth_status(utilization):
        if utilization >= 95:
            return 'Critical'
        elif utilization >= 80:
            return 'High'
        elif utilization >= 60:
            return 'Moderate'
        else:
            return 'Good'

    df['berth_status'] = df['berth_utilization_pct'].apply(get_berth_status)

    # FEATURE 5: Cranes in Operation
    df['cranes_in_use'] = (df['berths_occupied'] * 3.5).clip(upper=MAX_CRANES)
    df['cranes_in_use'] = df['cranes_in_use'].round(0).astype(int)

    # FEATURE 6: Available Cranes
    df['available_cranes'] = (MAX_CRANES - df['cranes_in_use']).clip(lower=0)

    # FEATURE 7: Crane Utilization Percentage
    df['crane_utilization_pct'] = (df['cranes_in_use'] / MAX_CRANES * 100).round(1)

    # FEATURE 8: Container Throughput (TEUs/hour)
    optimal_util = 65
    util_deviation = np.abs(df['berth_utilization_pct'] - optimal_util)
    efficiency_factor = 1 - (util_deviation / 100) * 0.5
    efficiency_factor = efficiency_factor.clip(lower=0.4, upper=1.0)

    df['container_throughput_teu_per_hour'] = (
            OPTIMAL_THROUGHPUT * df['berths_occupied'] * efficiency_factor
    ).round(0).astype(int)

    # FEATURE 9: Average Ship Waiting Time (hours)
    base_wait = 2
    congestion_factor = np.where(
        df['berth_utilization_pct'] > 80,
        ((df['berth_utilization_pct'] - 80) / 20) ** 2,
        0
    )

    df['avg_waiting_time_hours'] = (
            base_wait +
            (df['ships_waiting'] / 10) +
            congestion_factor * 5
    ).round(1)

    # FEATURE 10: Vessel Turnaround Time (hours)
    base_turnaround = 24
    np.random.seed(42)
    df['vessel_turnaround_time_hours'] = (
            base_turnaround +
            df['avg_waiting_time_hours'] +
            np.random.normal(0, 2, len(df))
    ).clip(lower=12, upper=72).round(1)

    # FEATURE 11: Port Efficiency Index (0-100)
    df['port_efficiency_index'] = (
            (1 - df['berth_utilization_pct'] / 100) * 30 +
            (df['container_throughput_teu_per_hour'] / (OPTIMAL_THROUGHPUT * MAX_BERTHS)) * 100 * 40 +
            (1 - df['avg_waiting_time_hours'] / 20) * 30
    ).clip(lower=0, upper=100).round(1)

    # FEATURE 12: Peak Hour Indicator
    if 'hour' in df.columns:
        df['is_peak_hour'] = df['hour'].between(8, 18).astype(int)
    else:
        df['is_peak_hour'] = 0

    # FEATURE 13: Shift Indicator
    if 'hour' in df.columns:
        conditions = [
            (df['hour'] >= 6) & (df['hour'] < 14),
            (df['hour'] >= 14) & (df['hour'] < 22),
            (df['hour'] >= 22) | (df['hour'] < 6)
        ]
        choices = ['Morning', 'Afternoon', 'Night']
        df['shift'] = np.select(conditions, choices, default='Night')
    else:
        df['shift'] = 'Unknown'

    print(f"✓ Added 13 port operations features:")
    print("  - berths_occupied (0-50)")
    print("  - berth_utilization_pct (0-100%)")
    print("  - available_berths (0-50)")
    print("  - berth_status (Good/Moderate/High/Critical)")
    print("  - cranes_in_use (0-200)")
    print("  - available_cranes (0-200)")
    print("  - crane_utilization_pct (0-100%)")
    print("  - container_throughput_teu_per_hour (TEUs/h)")
    print("  - avg_waiting_time_hours (hours)")
    print("  - vessel_turnaround_time_hours (hours)")
    print("  - port_efficiency_index (0-100)")
    print("  - is_peak_hour (0/1)")
    print("  - shift (Morning/Afternoon/Night)")
    print()

    print("Port Operations Statistics:")
    print(f"  Average berth utilization: {df['berth_utilization_pct'].mean():.1f}%")
    print(f"  Average cranes in use: {df['cranes_in_use'].mean():.0f}")
    print(f"  Average throughput: {df['container_throughput_teu_per_hour'].mean():.0f} TEUs/h")
    print(f"  Average waiting time: {df['avg_waiting_time_hours'].mean():.1f} hours")
    print(f"  Average port efficiency: {df['port_efficiency_index'].mean():.1f}/100")
    print()

    return df


if __name__ == "__main__":
    import sys
    from pathlib import Path

    project_root = Path(__file__).parent.parent.parent
    sys.path.append(str(project_root))

    dates = pd.date_range('2024-01-01', '2024-12-31', freq='h')
    df_test = pd.DataFrame({
        'timestamp': dates,
        'ships_waiting': np.random.randint(10, 60, len(dates)),
        'hour': dates.hour
    })

    df_with_ops = add_port_operations_features(df_test)

    print("\nSample data with port operations features:")
    print(df_with_ops[['timestamp', 'ships_waiting', 'berths_occupied',
                       'berth_utilization_pct', 'port_efficiency_index']].head(10))