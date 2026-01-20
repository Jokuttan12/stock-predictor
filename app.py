import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from prophet import Prophet
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.title("📈 AI Stock Predictor")
st.markdown("*Fast Prophet forecasts*")

ticker = st.text_input("Stock", "AAPL").upper()
days = st.slider("Days ahead", 1, 30, 7)

if st.button("🚀 Predict", type="primary"):
    with st.spinner("Analyzing..."):
        # Download data
        data = yf.download(ticker, period="2y", progress=False)['Close']
        data=
        if len(data) < 100:
            st.error("❌ Need more data")
        else:
            # Prophet forecast
            df = pd.DataFrame({'ds': data.index, 'y': data.values})
            m = Prophet(daily_seasonality=True)
            m.fit(df.tail(365))  # Last year
            
            future = m.make_future_dataframe(periods=days)
            forecast = m.predict(future)
            
            # Plot
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=df.tail(180)['ds'], y=df.tail(180)['y'], 
                                   name='Recent', line=dict(width=2)))
            fig.add_trace(go.Scatter(x=forecast.tail(days+10)['ds'], 
                                   y=forecast.tail(days+10)['yhat'], 
                                   name='Forecast', line=dict(dash='dash', width=3)))
            fig.update_layout(title=f"{ticker} - Next {days} Days", height=500)
            st.plotly_chart(fig, use_container_width=True)
            
            latest = df['y'].iloc[-1]
            pred_price = forecast['yhat'].iloc[-1]
            st.metric("Latest Price", f"${latest:.2f}", f"${pred_price:.2f}")
            
            st.success("✅ Facebook Prophet AI forecast complete!")
