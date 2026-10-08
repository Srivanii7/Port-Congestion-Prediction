"""
Add weather features to port congestion data
Based on Singapore's known weather patterns
"""
import pandas as pd
import numpy as np


def add_weather_features(df):
    """
    Add weather-related features to the dataset

    Singapore weather patterns:
    - Southwest Monsoon: May-September (drier, windier)
    - Northeast Monsoon: November-March (wetter, storms)
    - Inter-monsoon: April, October (variable)

    Args:
        df: DataFrame with timestamp and month columns

    Returns:
        DataFrame with added weather features
    """
    print("Adding weather features based on Singapore climate patterns...")

    # Ensure we have month column
    if 'month' not in df.columns:
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df['month'] = df['timestamp'].dt.month

    # FEATURE 1: Monsoon season indicator
    # Northeast monsoon (wet): Nov-Jan (11, 12, 1)
    # Southwest monsoon (dry): May-Sep (5, 6, 7, 8, 9)
    northeast_monsoon = [11, 12, 1, 2, 3]
    southwest_monsoon = [5, 6, 7, 8, 9]

    df['is_northeast_monsoon'] = df['month'].isin(northeast_monsoon).astype(int)
    df['is_southwest_monsoon'] = df['month'].isin(southwest_monsoon).astype(int)
    df['is_inter_monsoon'] = (~df['month'].isin(northeast_monsoon + southwest_monsoon)).astype(int)

    # FEATURE 2: Wind speed (km/h)
    # Higher during monsoons, especially Southwest (May-Sep)
    base_wind = 15  # Average wind speed in Singapore

    # Southwest monsoon has higher winds
    wind_variation = np.where(
        df['is_southwest_monsoon'] == 1,
        np.random.normal(8, 3, len(df)),  # Higher winds
        np.where(
            df['is_northeast_monsoon'] == 1,
            np.random.normal(5, 2, len(df)),  # Moderate winds
            np.random.normal(3, 2, len(df))  # Lower winds
        )
    )

    df['wind_speed_kmh'] = base_wind + wind_variation
    df['wind_speed_kmh'] = df['wind_speed_kmh'].clip(lower=5, upper=40)
    df['wind_speed_kmh'] = df['wind_speed_kmh'].round(1)

    # FEATURE 3: Rainfall/precipitation indicator
    # Higher during Northeast monsoon (Nov-Mar)
    df['rainfall_mm'] = np.where(
        df['is_northeast_monsoon'] == 1,
        np.random.gamma(2, 10, len(df)),  # Higher rainfall
        np.random.gamma(1, 5, len(df))  # Lower rainfall
    )
    df['rainfall_mm'] = df['rainfall_mm'].clip(lower=0, upper=150)
    df['rainfall_mm'] = df['rainfall_mm'].round(1)

    # FEATURE 4: Visibility (km)
    # Reduced during heavy rain and monsoons
    base_visibility = 10  # Good visibility baseline

    # Visibility decreases with rainfall
    visibility_reduction = df['rainfall_mm'] / 30  # More rain = less visibility
    df['visibility_km'] = base_visibility - visibility_reduction - \
                          (df['is_northeast_monsoon'] * 1.5)  # Extra reduction in monsoon

    df['visibility_km'] = df['visibility_km'].clip(lower=1, upper=10)
    df['visibility_km'] = df['visibility_km'].round(1)

    # FEATURE 5: Weather severity index (0-100)
    # Composite score: higher = worse weather for port operations
    df['weather_severity'] = (
                                     (df['wind_speed_kmh'] / 40) * 30 +  # Wind contribution (30%)
                                     (df['rainfall_mm'] / 150) * 40 +  # Rain contribution (40%)
                                     ((10 - df['visibility_km']) / 10) * 30  # Visibility contribution (30%)
                             ) * 100

    df['weather_severity'] = df['weather_severity'].clip(lower=0, upper=100)
    df['weather_severity'] = df['weather_severity'].round(1)

    # FEATURE 6: Weather condition category
    def categorize_weather(row):
        if row['weather_severity'] > 70:
            return 'Severe'
        elif row['weather_severity'] > 50:
            return 'Poor'
        elif row['weather_severity'] > 30:
            return 'Moderate'
        else:
            return 'Good'

    df['weather_condition'] = df.apply(categorize_weather, axis=1)

    print(f"✓ Added 7 weather features:")
    print("  - is_northeast_monsoon (Nov-Mar wet season)")
    print("  - is_southwest_monsoon (May-Sep dry season)")
    print("  - is_inter_monsoon (transition periods)")
    print("  - wind_speed_kmh (5-40 km/h)")
    print("  - rainfall_mm (0-150 mm)")
    print("  - visibility_km (1-10 km)")
    print("  - weather_severity (0-100 composite score)")
    print("  - weather_condition (Good/Moderate/Poor/Severe)")
    print()

    # Show weather statistics
    print("Weather Statistics:")
    print(f"  Average wind speed: {df['wind_speed_kmh'].mean():.1f} km/h")
    print(f"  Average rainfall: {df['rainfall_mm'].mean():.1f} mm")
    print(f"  Average visibility: {df['visibility_km'].mean():.1f} km")
    print(f"  Average weather severity: {df['weather_severity'].mean():.1f}/100")
    print()

    return df


if __name__ == "__main__":
    # Test the weather feature addition
    import sys
    from pathlib import Path

    project_root = Path(__file__).parent.parent.parent
    sys.path.append(str(project_root))

    # Create sample data
    dates = pd.date_range('2024-01-01', '2024-12-31', freq='H')
    df_test = pd.DataFrame({
        'timestamp': dates,
        'ships_waiting': np.random.randint(10, 50, len(dates))
    })

    # Add weather features
    df_with_weather = add_weather_features(df_test)

    print("\nSample data with weather features:")
    print(df_with_weather.head(10))

    print("\nWeather condition distribution:")
    print(df_with_weather['weather_condition'].value_counts())
