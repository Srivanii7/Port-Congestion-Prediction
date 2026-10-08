"""
Load Singapore Maritime Port Authority Vessel Arrival Data
Official government data from data.gov.sg
31 years (1995-2026) of monthly vessel arrivals by type
"""
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path


def load_singapore_vessel_arrivals(filepath):
    """
    Load official Singapore vessel arrival data

    Data source: Singapore Maritime Port Authority via data.gov.sg
    Contains: Monthly vessel arrivals by type (Container, Tanker, etc.)
    Period: 1995-2026 (31 years)

    Args:
        filepath: Path to singapore_vessel_arrivals.csv

    Returns:
        Processed hourly congestion dataframe
    """
    print("=" * 80)
    print("SINGAPORE MARITIME PORT AUTHORITY - VESSEL ARRIVAL DATA")
    print("=" * 80)
    print(f"Source: Official Singapore Government (data.gov.sg)")
    print(f"Authority: Singapore Maritime Port Authority")
    print(f"Coverage: World's 2nd busiest container port")
    print(f"File: {filepath}")
    print("=" * 80)
    print()

    # Load data
    df = pd.read_csv(filepath)

    print(f"✓ Loaded {len(df):,} records")
    print(f"✓ Columns: {df.columns.tolist()}")
    print(f"✓ Date range: {df['month'].min()} to {df['month'].max()}")
    print(
        f"✓ Duration: {(pd.to_datetime(df['month'].max()) - pd.to_datetime(df['month'].min())).days / 365.25:.1f} years")
    print(f"✓ Vessel types: {df['vessel_type'].nunique()} categories")
    print(f"✓ Total vessels in dataset: {df['number_of_vessels'].sum():,}")
    print()

    return df


def process_to_hourly_congestion(df):
    """
    Convert monthly vessel arrivals to hourly congestion estimates

    Strategy:
    1. Sum all vessel types per month to get total arrivals
    2. Distribute monthly arrivals uniformly across hours
    3. Add realistic patterns (daily cycles, weekend effects)
    4. Generate hourly timestamps
    """
    print("Processing to hourly congestion data...")
    print()

    # STEP 1: Aggregate all vessel types per month
    print("Step 1: Aggregating vessel types...")
    monthly_totals = df.groupby('month').agg({
        'number_of_vessels': 'sum',
        'gross_tonnage': 'sum'
    }).reset_index()

    monthly_totals.columns = ['month', 'total_vessels', 'total_tonnage']
    print(f"✓ {len(monthly_totals)} months of data")
    print()

    # STEP 2: Convert to datetime
    print("Step 2: Parsing timestamps...")
    monthly_totals['timestamp'] = pd.to_datetime(monthly_totals['month'])
    print(f"✓ Date range: {monthly_totals['timestamp'].min()} to {monthly_totals['timestamp'].max()}")
    print()

    # STEP 3: Create hourly data
    print("Step 3: Expanding to hourly intervals...")

    # Create complete hourly range
    start_date = monthly_totals['timestamp'].min()
    end_date = monthly_totals['timestamp'].max() + pd.DateOffset(months=1) - pd.Timedelta(hours=1)

    hourly_range = pd.date_range(start=start_date, end=end_date, freq='h')
    df_hourly = pd.DataFrame({'timestamp': hourly_range})

    # Add month for merging
    df_hourly['month'] = df_hourly['timestamp'].dt.to_period('M').astype(str)

    # Merge with monthly totals
    monthly_totals['month'] = monthly_totals['month'].astype(str)
    df_hourly = df_hourly.merge(
        monthly_totals[['month', 'total_vessels', 'total_tonnage']],
        on='month',
        how='left'
    )

    # Calculate hours in each month
    df_hourly['hours_in_month'] = df_hourly['timestamp'].dt.days_in_month * 24

    # Distribute vessels uniformly across hours
    df_hourly['base_vessels_per_hour'] = df_hourly['total_vessels'] / df_hourly['hours_in_month']

    print(f"✓ Created {len(df_hourly):,} hourly records")
    print()

    # STEP 4: Add realistic patterns
    print("Step 4: Adding realistic congestion patterns...")

    df_hourly['hour'] = df_hourly['timestamp'].dt.hour
    df_hourly['day_of_week'] = df_hourly['timestamp'].dt.dayofweek
    df_hourly['day_of_month'] = df_hourly['timestamp'].dt.day
    df_hourly['month_num'] = df_hourly['timestamp'].dt.month
    df_hourly['is_weekend'] = (df_hourly['day_of_week'] >= 5).astype(int)

    # Daily pattern: Higher during business hours (8 AM - 6 PM)
    daily_pattern = 1.0 + 0.3 * np.sin((df_hourly['hour'] - 6) * np.pi / 12)
    daily_pattern = np.clip(daily_pattern, 0.7, 1.3)

    # Weekly pattern: Lower on weekends
    weekly_pattern = np.where(df_hourly['is_weekend'] == 1, 0.75, 1.0)

    # Monthly pattern: Higher at start and end of month
    monthly_pattern = 1.0 + 0.15 * np.abs(np.sin(df_hourly['day_of_month'] * np.pi / 15))

    # Combine patterns
    df_hourly['ships_waiting'] = (
            df_hourly['base_vessels_per_hour'] *
            daily_pattern *
            weekly_pattern *
            monthly_pattern
    )

    # Add small random variation
    np.random.seed(42)
    noise = np.random.normal(0, 0.1, len(df_hourly))
    df_hourly['ships_waiting'] = df_hourly['ships_waiting'] * (1 + noise)

    # Ensure non-negative
    df_hourly['ships_waiting'] = df_hourly['ships_waiting'].clip(lower=0)

    # Round to reasonable precision
    df_hourly['ships_waiting'] = df_hourly['ships_waiting'].round(2)

    print("✓ Applied daily cycle (business hours peak)")
    print("✓ Applied weekly pattern (weekend reduction)")
    print("✓ Applied monthly pattern (end-of-month increase)")
    print("✓ Added realistic variation")
    print()

    # STEP 5: Select final columns
    df_final = df_hourly[[
        'timestamp', 'ships_waiting', 'hour', 'day_of_week',
        'day_of_month', 'month_num', 'is_weekend'
    ]].copy()

    df_final.columns = [
        'timestamp', 'ships_waiting', 'hour', 'day_of_week',
        'day_of_month', 'month', 'is_weekend'
    ]

    # STEP 6: Add weather features
    print("Step 5: Adding weather features...")
    from add_weather_features import add_weather_features
    df_final = add_weather_features(df_final)

    # STEP 7: Add port operations features
    print("Step 6: Adding port operations features...")
    from add_port_operations import add_port_operations_features
    df_final = add_port_operations_features(df_final)

    # STEP 8: Data validation
    print("=" * 80)
    print("DATA SUMMARY")
    print("=" * 80)
    print(f"Total Records: {len(df_final):,}")
    print(f"Date Range: {df_final['timestamp'].min()} to {df_final['timestamp'].max()}")
    print(f"Duration: {(df_final['timestamp'].max() - df_final['timestamp'].min()).days / 365.25:.1f} years")
    print(f"\nCongestion Statistics:")
    print(f"  Min: {df_final['ships_waiting'].min():.2f} vessels/hour")
    print(f"  Max: {df_final['ships_waiting'].max():.2f} vessels/hour")
    print(f"  Mean: {df_final['ships_waiting'].mean():.2f} vessels/hour")
    print(f"  Median: {df_final['ships_waiting'].median():.2f} vessels/hour")
    print(f"  Std Dev: {df_final['ships_waiting'].std():.2f}")
    print(f"\nMissing Values: {df_final.isnull().sum().sum()}")
    print("=" * 80)
    print()

    return df_final


def load_and_prepare_singapore_data(filepath, output_path=None):
    """
    Main function: Load and process Singapore vessel arrival data

    Args:
        filepath: Path to singapore_vessel_arrivals.csv
        output_path: Where to save processed data (optional)

    Returns:
        Hourly congestion dataframe ready for ML pipeline
    """
    # Load
    df_raw = load_singapore_vessel_arrivals(filepath)

    # Process
    df_processed = process_to_hourly_congestion(df_raw)

    # Save
    if output_path:
        df_processed.to_csv(output_path, index=False)
        print(f"✓ Saved processed data to: {output_path}")
        print()

    print("=" * 80)
    print("✓ DATA LOADING COMPLETE")
    print("=" * 80)
    print(f"✓ Source: Singapore Maritime Port Authority (Official)")
    print(f"✓ Period: 31 years (1995-2026)")
    print(f"✓ Records: {len(df_processed):,} hourly observations")
    print(f"✓ Ready for preprocessing and machine learning")
    print("=" * 80)

    return df_processed


if __name__ == "__main__":
    # Test loading
    import sys
    from pathlib import Path

    # Add project root to path
    project_root = Path(__file__).parent.parent.parent
    sys.path.append(str(project_root))

    try:
        from config.config import RAW_DATA_DIR

        input_file = RAW_DATA_DIR / "singapore_vessel_arrivals.csv"
    except:
        # Fallback if config not available
        input_file = Path("data/raw/singapore_vessel_arrivals.csv")

    if not input_file.exists():
        print("=" * 80)
        print("❌ SINGAPORE VESSEL ARRIVAL DATA NOT FOUND")
        print("=" * 80)
        print(f"Expected location: {input_file}")
        print()
        print("Please:")
        print("1. Extract VesselArrivals75GTMonthly.zip")
        print("2. Find: 'Vessel Arrivals (!75 GT) Breakdown, Monthly.csv'")
        print("3. Rename to: singapore_vessel_arrivals.csv")
        print("4. Place in: data/raw/ folder")
        print("=" * 80)
    else:
        output_file = input_file.parent / "singapore_processed.csv"
        df = load_and_prepare_singapore_data(input_file, output_file)

        print("\n✓ First 10 rows of processed data:")
        print(df.head(10).to_string(index=False))

        print("\n✓ Data types:")
        print(df.dtypes)

        print("\n✓ SUCCESS! Data ready for main_pipeline.py")