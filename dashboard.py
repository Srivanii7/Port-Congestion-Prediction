"""
Port Traffic Forecasting Dashboard
Ocean-Themed | Clear UI | Scenario Selection
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
import os
import warnings

warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Port Traffic Forecasting",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# OCEAN THEME - Beautiful Blues & Teals
st.markdown("""
<style>
    * {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }

    html, body, [data-testid="stAppViewContainer"] {
        background-color: #e3f2fd;
    }

    .main {
        background-color: #e3f2fd;
    }

    /* HEADER */
    .header {
        background: linear-gradient(135deg, #1a5f7a 0%, #2a8fb6 50%, #17a2b8 100%);
        padding: 3rem 2.5rem;
        border-radius: 15px;
        margin: -1rem -1rem 2.5rem -1rem;
        box-shadow: 0 8px 25px rgba(26, 95, 122, 0.3);
        border-bottom: 5px solid #20c997;
    }

    .header-title {
        color: #ffffff;
        font-size: 3rem;
        font-weight: 800;
        margin: 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        letter-spacing: 1px;
    }

    .header-subtitle {
        color: #b3e5fc;
        font-size: 1.2rem;
        margin: 0.5rem 0 0 0;
        font-weight: 500;
    }

    /* CARDS */
    .metric-card {
        background: linear-gradient(135deg, #ffffff 0%, #e1f5fe 100%);
        padding: 2rem;
        border-radius: 12px;
        border: 2px solid #b3e5fc;
        box-shadow: 0 4px 12px rgba(26, 95, 122, 0.1);
        transition: all 0.3s ease;
    }

    .metric-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 20px rgba(26, 95, 122, 0.2);
        border-color: #17a2b8;
    }

    .metric-label {
        color: #1a5f7a;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 0.8rem;
        font-weight: 700;
    }

    .metric-value {
        color: #0d3b66;
        font-size: 2.8rem;
        font-weight: 800;
        margin: 0.5rem 0;
    }

    .metric-unit {
        color: #2a8fb6;
        font-size: 1rem;
        font-weight: 500;
    }

    /* SECTIONS */
    .section {
        background: linear-gradient(135deg, #ffffff 0%, #f0f8ff 100%);
        padding: 2rem;
        border-radius: 12px;
        border: 2px solid #b3e5fc;
        margin-bottom: 2.5rem;
        box-shadow: 0 4px 15px rgba(26, 95, 122, 0.1);
    }

    .section-title {
        color: #0d3b66;
        font-size: 1.5rem;
        font-weight: 800;
        margin: 0 0 1.5rem 0;
        padding-bottom: 1rem;
        border-bottom: 4px solid #17a2b8;
        letter-spacing: 0.5px;
    }

    /* BUTTONS */
    .stButton > button {
        background-color: #17a2b8;
        color: #ffffff;
        border: 2px solid #17a2b8;
        border-radius: 10px;
        font-weight: 700;
        padding: 0.8rem 2rem;
        font-size: 1rem;
        transition: all 0.3s ease;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .stButton > button:hover {
        background-color: #1a5f7a;
        border-color: #1a5f7a;
        box-shadow: 0 6px 15px rgba(26, 95, 122, 0.3);
        transform: translateY(-2px);
    }

    /* SCENARIO SELECTION */
    .scenario-container {
        background: linear-gradient(135deg, #ffffff 0%, #f0f8ff 100%);
        padding: 2.5rem;
        border-radius: 12px;
        border: 3px solid #17a2b8;
        margin-bottom: 2rem;
        box-shadow: 0 6px 20px rgba(26, 95, 122, 0.15);
    }

    .scenario-title {
        color: #0d3b66;
        font-size: 1.4rem;
        font-weight: 800;
        margin-bottom: 1.5rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .scenario-subtitle {
        color: #1a5f7a;
        font-size: 1.1rem;
        font-weight: 600;
        margin-bottom: 1rem;
    }

    /* CURRENT STATE */
    .current-state {
        background: linear-gradient(135deg, #b3e5fc 0%, #80deea 100%);
        border: 3px solid #17a2b8;
        padding: 2.5rem;
        border-radius: 12px;
        margin-bottom: 2.5rem;
        box-shadow: 0 6px 20px rgba(26, 95, 122, 0.2);
    }

    .current-state-label {
        color: #0d3b66;
        font-size: 1rem;
        text-transform: uppercase;
        font-weight: 800;
        margin-bottom: 1rem;
        letter-spacing: 1.5px;
    }

    .current-state-value {
        color: #0d3b66;
        font-size: 3rem;
        font-weight: 800;
    }

    /* TREND */
    .trend-box {
        text-align: center;
        padding: 2.5rem;
        border-radius: 12px;
        border: 3px solid;
        font-weight: 800;
    }

    .trend-decreasing {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border-color: #27ae60;
        color: #1b5e20;
    }

    .trend-increasing {
        background: linear-gradient(135deg, #ffebee 0%, #ffcdd2 100%);
        border-color: #e74c3c;
        color: #b71c1c;
    }

    .trend-icon {
        font-size: 3.5rem;
        margin-bottom: 1rem;
    }

    .trend-text {
        font-size: 1.4rem;
        letter-spacing: 1px;
    }

    /* DAY CARD */
    .day-card {
        background: linear-gradient(135deg, #ffffff 0%, #f0f8ff 100%);
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #b3e5fc;
        margin-bottom: 1.2rem;
        box-shadow: 0 2px 8px rgba(26, 95, 122, 0.08);
    }

    .day-title {
        color: #0d3b66;
        font-weight: 800;
        font-size: 1.2rem;
        margin-bottom: 1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .day-stats {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 1rem;
    }

    .stat {
        text-align: center;
        background: linear-gradient(135deg, #e1f5fe 0%, #b3e5fc 100%);
        padding: 1rem;
        border-radius: 8px;
        border: 2px solid #80deea;
    }

    .stat-label {
        color: #0d3b66;
        font-size: 0.85rem;
        text-transform: uppercase;
        font-weight: 800;
        margin-bottom: 0.5rem;
        letter-spacing: 1px;
    }

    .stat-value {
        color: #0d3b66;
        font-size: 1.5rem;
        font-weight: 800;
    }

    /* ALERT BOX */
    .alert-box {
        background: linear-gradient(135deg, #e8f5e9 0%, #c8e6c9 100%);
        border: 3px solid #27ae60;
        padding: 2.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(39, 174, 96, 0.2);
    }

    .alert-icon {
        font-size: 4rem;
        margin-bottom: 1rem;
    }

    .alert-title {
        color: #1b5e20;
        font-weight: 800;
        font-size: 1.3rem;
        margin-bottom: 0.5rem;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    .alert-text {
        color: #2e7d32;
        font-size: 1.1rem;
        font-weight: 600;
    }

    /* TABS */
    .stTabs [data-baseweb="tab-list"] {
        gap: 1rem;
        border-bottom: 3px solid #b3e5fc;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 1rem 2rem;
        border-bottom: 4px solid transparent;
        color: #2a8fb6;
        font-weight: 800;
        font-size: 1.1rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        transition: all 0.3s ease;
    }

    .stTabs [aria-selected="true"] {
        border-bottom-color: #17a2b8;
        color: #0d3b66;
    }

    /* TABLE */
    .stDataFrame {
        background-color: #f0f8ff;
        border: 2px solid #b3e5fc;
    }

    /* SIDEBAR */
    [data-testid="stSidebar"] {
        background-color: #e3f2fd;
    }
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown("""
<div class="header">
    <h1 class="header-title">🌊 PORT TRAFFIC FORECASTING</h1>
    <p class="header-subtitle">LSTM-Based Predictions | Real-Time Port Operations</p>
</div>
""", unsafe_allow_html=True)


# Load data
@st.cache_data
def load_historical_data():
    try:
        data_path = r'C:\Users\sanma\Documents\_Project\port_congestion_ml\data\processed\features_engineered.csv'
        df = pd.read_csv(data_path)
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        return df
    except Exception as e:
        st.error(f"❌ Error loading data: {e}")
        return None


def load_predictions(days):
    """Load predictions from CSV file"""
    try:
        csv_path = f"predictions_next_{days}_days.csv"
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            return df
        else:
            return None
    except Exception as e:
        st.error(f"❌ Error loading predictions: {e}")
        return None


# Load historical data
df_hist = load_historical_data()

if df_hist is None:
    st.error("❌ Unable to load historical data.")
    st.stop()

# ============= MAIN PAGE: SCENARIO SELECTION =============

st.markdown("""
<div class="scenario-container">
    <h2 class="scenario-title">📋 Select Forecast Settings</h2>
</div>
""", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown(f"""
    <div style="color: #0d3b66; font-size: 1.1rem; font-weight: 700; margin-bottom: 0.8rem; text-transform: uppercase; letter-spacing: 1px;">
        ⚙️ Operational Scenario
    </div>
    """, unsafe_allow_html=True)

    selected_scenario = st.selectbox(
        "Choose scenario:",
        [
            "📊 Normal Operations",
            "⚠️ Peak Congestion",
            "🌊 Weekend Activity",
            "🌧️ Monsoon Weather"
        ],
        label_visibility="collapsed"
    )

with col2:
    st.markdown(f"""
    <div style="color: #0d3b66; font-size: 1.1rem; font-weight: 700; margin-bottom: 0.8rem; text-transform: uppercase; letter-spacing: 1px;">
        📅 Forecast Days
    </div>
    """, unsafe_allow_html=True)

    forecast_days = st.selectbox(
        "Select days:",
        [3, 5, 7],
        format_func=lambda x: f"{x} Days",
        label_visibility="collapsed"
    )

# Generate button
st.markdown("")
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    generate_btn = st.button("🔮 GENERATE FORECAST", use_container_width=True)

st.markdown("")

# ============= LOAD PREDICTIONS =============

if generate_btn:
    forecast_df = load_predictions(forecast_days)

    if forecast_df is None:
        st.error(f"""
        ❌ **Predictions file not found!**

        Please run the console script first to generate predictions:

        ```
        py -3.11 predict_future_congestion.py
        ```

        Then come back and click "GENERATE FORECAST" again.
        """)
        st.stop()

    # Get current state
    last_ts = df_hist['timestamp'].iloc[-1]
    current_cong = df_hist['ships_waiting'].iloc[-1]

    # Detect column name
    pred_col = None
    for col in forecast_df.columns:
        if col != 'timestamp' and col not in ['date', 'day_name']:
            pred_col = col
            break

    if pred_col is None:
        st.error("❌ Could not find prediction column in CSV")
        st.stop()

    # Create tabs
    tab1, tab2 = st.tabs(["🔮 PREDICTIONS", "📈 ANALYTICS"])

    # ============= TAB 1: PREDICTIONS =============
    with tab1:

        # Current state
        st.markdown(f"""
        <div class="current-state">
            <div class="current-state-label">📍 CURRENT STATE</div>
            <div style="color: #0d3b66; margin-bottom: 1rem; font-size: 1.1rem; font-weight: 600;">
                {last_ts.strftime('%Y-%m-%d %H:%M')}
            </div>
            <div class="current-state-value">{current_cong:.2f} ships</div>
            <div style="color: #0d3b66; margin-top: 1rem; font-size: 1.2rem; font-weight: 700;">
                Level: {'🟢 Low' if current_cong < 10 else '🟡 Medium' if current_cong < 20 else '🟠 High' if current_cong < 30 else '🔴 Critical'}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Daily stats
        forecast_df['date'] = forecast_df['timestamp'].dt.date
        forecast_df['day_name'] = forecast_df['timestamp'].dt.strftime('%A')

        daily = forecast_df.groupby(['date', 'day_name']).agg({
            pred_col: ['mean', 'min', 'max']
        }).reset_index()
        daily.columns = ['date', 'day_name', 'avg', 'min', 'max']
        daily = daily.round(2)

        # Trend
        trend_change = forecast_df[pred_col].iloc[-1] - current_cong

        col1, col2 = st.columns([1, 2])

        with col1:
            if trend_change < 0:
                st.markdown(f"""
                <div class="trend-box trend-decreasing">
                    <div class="trend-icon">📉</div>
                    <div class="trend-text">DECREASING</div>
                    <div style="font-size: 1.1rem; margin-top: 1rem;">{trend_change:.2f} ships</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="trend-box trend-increasing">
                    <div class="trend-icon">📈</div>
                    <div class="trend-text">INCREASING</div>
                    <div style="font-size: 1.1rem; margin-top: 1rem;">{trend_change:+.2f} ships</div>
                </div>
                """, unsafe_allow_html=True)

        with col2:
            col_a, col_b, col_c, col_d = st.columns(4)
            with col_a:
                st.metric("AVG", f"{forecast_df[pred_col].mean():.2f}")
            with col_b:
                st.metric("MIN", f"{forecast_df[pred_col].min():.2f}")
            with col_c:
                st.metric("MAX", f"{forecast_df[pred_col].max():.2f}")
            with col_d:
                st.metric("STD", f"{forecast_df[pred_col].std():.2f}")

        st.markdown("")
        st.markdown('<div class="section-title">📊 24-Hour Forecast Chart</div>', unsafe_allow_html=True)

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=forecast_df['timestamp'].head(24),
            y=forecast_df[pred_col].head(24),
            marker_color='#17a2b8',
            name='Predicted',
            text=forecast_df[pred_col].head(24).round(2),
            textposition='outside'
        ))
        fig.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=20, b=20),
            hovermode='x unified',
            paper_bgcolor='#f0f8ff',
            plot_bgcolor='#ffffff',
            font=dict(color='#0d3b66', size=12),
            xaxis=dict(showgrid=True, gridcolor='#b3e5fc'),
            yaxis=dict(showgrid=True, gridcolor='#b3e5fc')
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

        st.markdown("")
        st.markdown('<div class="section-title">📅 Daily Breakdown</div>', unsafe_allow_html=True)

        for idx, row in daily.iterrows():
            st.markdown(f"""
            <div class="day-card">
                <div class="day-title">Day {idx + 1} - {row['day_name'].upper()}</div>
                <div class="day-stats">
                    <div class="stat">
                        <div class="stat-label">Average</div>
                        <div class="stat-value">{row['avg']:.2f}</div>
                    </div>
                    <div class="stat">
                        <div class="stat-label">Minimum</div>
                        <div class="stat-value">{row['min']:.2f}</div>
                    </div>
                    <div class="stat">
                        <div class="stat-label">Maximum</div>
                        <div class="stat-value">{row['max']:.2f}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")
        st.markdown('<div class="section-title">⚠️ Congestion Alerts</div>', unsafe_allow_html=True)

        high_alerts = forecast_df[forecast_df[pred_col] >= 20]

        if len(high_alerts) == 0:
            st.markdown("""
            <div class="alert-box">
                <div class="alert-icon">✅</div>
                <div class="alert-title">No High Congestion</div>
                <div class="alert-text">Port operations will remain normal</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info(f"⚠️ Found {len(high_alerts)} high congestion periods")

        st.markdown("")
        st.markdown('<div class="section-title">📋 All Predictions</div>', unsafe_allow_html=True)

        table_df = forecast_df.copy()
        table_df['timestamp'] = table_df['timestamp'].dt.strftime('%Y-%m-%d %H:%M')
        table_df['level'] = table_df[pred_col].apply(
            lambda x: '🟢 Low' if x < 10 else '🟡 Medium' if x < 20 else '🟠 High' if x < 30 else '🔴 Critical'
        )

        display_cols = ['timestamp', pred_col, 'level']
        display_table = table_df[display_cols].copy()
        display_table.columns = ['Time', 'Ships', 'Level']

        st.dataframe(display_table, use_container_width=True, hide_index=True, height=400)

        st.markdown("")
        csv = forecast_df.to_csv(index=False)
        st.download_button("📥 Download Forecast CSV", csv, f"forecast_{forecast_days}_days.csv", "text/csv",
                           use_container_width=True)

    # ============= TAB 2: ANALYTICS =============
    with tab2:
        st.markdown('<div class="section-title">📊 Historical Hourly Patterns</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="color: #2a8fb6; font-size: 1rem; margin-bottom: 1.5rem; font-weight: 600;">
        Average congestion by hour of day from 31 years of historical data.
        </div>
        """, unsafe_allow_html=True)

        hourly = df_hist.groupby(df_hist['timestamp'].dt.hour)['ships_waiting'].mean()

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hourly.index,
            y=hourly.values,
            mode='lines+markers',
            line=dict(color='#17a2b8', width=3),
            marker=dict(size=10, color='#0d3b66'),
            fill='tozeroy',
            fillcolor='rgba(23, 162, 184, 0.2)',
            name='Average Congestion'
        ))
        fig.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor='#f0f8ff',
            plot_bgcolor='#ffffff',
            font=dict(color='#0d3b66', size=12),
            xaxis_title="Hour of Day",
            yaxis_title="Ships Waiting",
            xaxis=dict(showgrid=True, gridcolor='#b3e5fc'),
            yaxis=dict(showgrid=True, gridcolor='#b3e5fc')
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

        st.markdown("")
        st.markdown('<div class="section-title">📈 Congestion Distribution</div>', unsafe_allow_html=True)
        st.markdown("""
        <div style="color: #2a8fb6; font-size: 1rem; margin-bottom: 1.5rem; font-weight: 600;">
        Frequency of different congestion levels in historical data.
        </div>
        """, unsafe_allow_html=True)

        bins = [0, 10, 20, 30, 100]
        labels = ['Low (<10)', 'Medium (10-20)', 'High (20-30)', 'Critical (>30)']
        df_hist_copy = df_hist.copy()
        df_hist_copy['level'] = pd.cut(df_hist_copy['ships_waiting'], bins=bins, labels=labels)
        dist = df_hist_copy['level'].value_counts().sort_index()

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=dist.index,
            y=dist.values,
            marker_color=['#27ae60', '#f39c12', '#e67e22', '#e74c3c'],
            text=dist.values,
            textposition='outside',
            name='Frequency'
        ))
        fig.update_layout(
            height=400,
            margin=dict(l=20, r=20, t=20, b=20),
            paper_bgcolor='#f0f8ff',
            plot_bgcolor='#ffffff',
            font=dict(color='#0d3b66', size=12),
            xaxis_title="Congestion Level",
            yaxis_title="Frequency",
            showlegend=False,
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='#b3e5fc')
        )
        st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #1a5f7a; font-size: 0.95rem; padding: 1.5rem; font-weight: 600;">
    🚢 Port Traffic Forecasting System | LSTM Deep Learning | Coimbatore Institute of Technology
</div>
""", unsafe_allow_html=True)