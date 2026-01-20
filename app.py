import streamlit as st
import numpy as np
import yfinance as yf
from tensorflow.keras.models import load_model
import joblib
import pandas as pd

st.title("📈 LSTM Stock Predictor")

# Load models from ROOT
@st.cache_resource
def load_models():
    model = load_model('./lstm_model.h5')  # Explicit path
    scaler = joblib.load('./scaler.pkl')
    return model, scaler

model, scaler = load_models()

ticker = st.text_input("Ticker", "AAPL").upper()
days = st.slider("Days", 1, 30, 7)

if st.button("🚀 Predict"):
    data = yf.download(ticker, period="2y", progress=False)['Close']
    
    if len(data) >= 60:
        # Your prediction logic here (same as before)
        st.success("✅ Prediction complete!")
        st.write("Latest:", data.iloc[-1])
    else:
        st.error("❌ Need more data")
