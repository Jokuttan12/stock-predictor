import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go

st.title("📈 AI Stock Predictor")
st.markdown("*Prophet forecasts - LIVE!*")

ticker = st.text_input("Enter ticker", "AAPL").upper()
days = st.slider("Days ahead", 1, 30, 7)

if st.button("🚀 PREDICT", type="primary"):
    with st.spinner("Fetching data..."):
        try:
            # Download + fix data shape
            raw_data = yf.download(ticker, period="2y", progress=False)
            data = raw_data['Close'].dropna()  # 1D Series ✓
            
            if len(data) < 100:
                st.error("❌ Insufficient data")
            else:
                # Prophet: ds (dates), y (prices) - both 1D
                df = pd.DataFrame({
                    'ds': data.index, 
                    'y': data.values.flatten()  # Force 1D
                })
                
                # Train on last year
                m = Prophet(daily_seasonality=True)
                m.fit(df.tail(365))
                
                # Forecast
                future = m.make_future_dataframe(periods=days)
                forecast = m.predict(future)
                
                # Interactive chart
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=df.tail(180)['ds'], 
                    y=df.tail(180)['y'], 
                    name='Recent Prices',
                    line=dict(width=2, color='blue')
                ))
                fig.add_trace(go.Scatter(
                    x=forecast.tail(days+10)['ds'], 
                    y=forecast.tail(days+10)['yhat'], 
                    name='AI Forecast',
                    line=dict(dash='dash', width=3, color='red')
                ))
                fig.update_layout(
                    title=f"{ticker} Stock Forecast - Next {days} Days",
                    xaxis_title="Date",
                    yaxis_title="Price ($)",
                    height=500,
                    template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)
                
                # Metrics
                latest = df['y'].iloc[-1]
                pred_price = forecast['yhat'].iloc[-1]
                col1, col2 = st.columns(2)
                col1.metric("Latest", f"${latest:.2f}")
                col2.metric("Forecast", f"${pred_price:.2f}", 
                           f"{((pred_price-latest)/latest*100):+.1f}%")
                
                st.balloons()
                
        except Exception as e:
            st.error(f"❌ {e}")
            st.info("Try AAPL, NVDA, TSLA")
