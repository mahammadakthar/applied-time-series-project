import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from statsmodels.tsa.stattools import acf
from statsmodels.tsa.seasonal import seasonal_decompose

def compute_rolling_average(series, window=10):
    """
    Compute moving average with dynamic window handling
    """
    return series.rolling(window=window, min_periods=1).mean()

def compute_autocorrelation(series, nlags=40):
    """
    Compute autocorrelation for periodicity finding
    """
    # handle NaNs
    clean_series = series.dropna()
    if len(clean_series) > nlags:
        autocorr = acf(clean_series, nlags=nlags, fft=True)
        return autocorr
    return []

def plot_hr_trend(features_df):
    """
    Line chart for Mean HR with Rolling Average
    """
    if 'Mean_HR' not in features_df.columns or features_df.empty:
        return go.Figure()
        
    features_df['Rolling_HR'] = compute_rolling_average(features_df['Mean_HR'], window=5)
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=features_df['segment_id'], y=features_df['Mean_HR'], 
                            mode='lines', name='Raw HR', opacity=0.5, line=dict(color='blue')))
    fig.add_trace(go.Scatter(x=features_df['segment_id'], y=features_df['Rolling_HR'], 
                            mode='lines', name='Trend (Rolling)', line=dict(color='red', width=2)))
    fig.update_layout(title="HR Trend Visualization",
                      xaxis_title="Window Index",
                      yaxis_title="Heart Rate (BPM)",
                      template="plotly_white")
    return fig

def plot_autocorrelation(features_df):
    """
    Bar chart for Auto-correlation components
    """
    if 'Mean_HR' not in features_df.columns or features_df.empty:
        return go.Figure()
        
    autocorr = compute_autocorrelation(features_df['Mean_HR'])
    if len(autocorr) == 0:
        return go.Figure()
        
    fig = go.Figure()
    fig.add_trace(go.Bar(x=list(range(len(autocorr))), y=autocorr, name='ACF'))
    fig.update_layout(title="Autocorrelation (Periodicity)",
                      xaxis_title="Lag",
                      yaxis_title="Autocorrelation",
                      template="plotly_white")
    return fig

def plot_seasonality(features_df):
    """
    Seasonal decomposition (Cycle plot)
    """
    if 'Mean_HR' not in features_df.columns or len(features_df) < 10:
        return go.Figure()
        
    # We require at least 2 periods for statsmodels seasonal_decompose
    # Assume period = 5 segments just for illustration if not enough data
    period = 5 if len(features_df) > 10 else 2
    try:
        series = features_df['Mean_HR'].fillna(features_df['Mean_HR'].mean())
        decomposition = seasonal_decompose(series, model='additive', period=period)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=features_df['segment_id'], y=decomposition.seasonal, 
                                mode='lines', name='Seasonal Cycle', line=dict(color='green')))
        fig.update_layout(title="Seasonal Cycle (Sleep/Wake Periodicity)",
                          xaxis_title="Window Index",
                          yaxis_title="Seasonal Component",
                          template="plotly_white")
        return fig
    except Exception as e:
        return go.Figure()

