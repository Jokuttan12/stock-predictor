import numpy as np
import yfinance as yf
from tensorflow.keras.models import load_model
import joblib

model = load_model('lstm_model.h5')
scaler = joblib.load('scaler.pkl')  # only if you really used it in training
seq_length = 60

POPULAR = ['AAPL', 'MSFT', 'NVDA', 'TSLA', 'GOOGL', 'AMZN', 'META',
           'NFLX', 'AMD', 'CRM', 'SPY', 'QQQ', 'BTC-USD']

while True:
    print("\n" + "="*50)
    print("📈 STOCK PREDICTOR (LSTM)")
    print("Popular:", ", ".join(POPULAR))
    ticker = input("\nEnter ticker (quit/list): ").strip().upper()

    if ticker.lower() in ["quit", "q", "exit"]:
        print("👋 Goodbye")
        break
    if ticker == "LIST":
        print("Tickers:", ", ".join(POPULAR))
        continue

    days_input = input("Days ahead (Enter=7): ").strip()
    if days_input == "":
        days = 7
    else:
        try:
            days = int(days_input)
        except ValueError:
            print("❌ Days must be a number")
            continue
    if not (1 <= days <= 30):
        print("❌ Days must be 1–30")
        continue

    try:
        print(f"📥 Downloading data for {ticker}...")
        data = yf.download(ticker, period="2y", auto_adjust=True, progress=False)["Close"].dropna()
        print(f"✅ Got {len(data)} closing prices")

        if len(data) < seq_length:
            print("❌ Not enough data (need at least 60 days)")
            continue

        # Simple min–max scaling per ticker (without external scaler)
        d_min, d_max = data.min(), data.max()
        data_norm = (data.values - d_min) / (d_max - d_min)
        seq = data_norm[-seq_length:].reshape(1, seq_length, 1)

        print("🤖 Running LSTM predictions...")
        preds_norm = []
        for i in range(days):
            pred = model.predict(seq, verbose=0)      # shape (1,1)
            value = float(pred[0, 0])
            preds_norm.append(value)
            # roll window and append prediction
            seq = np.roll(seq, -1, axis=1)
            seq[0, -1, 0] = value

        # Inverse scale
        preds = np.array(preds_norm) * (d_max - d_min) + d_min

        last_price = float(data.iloc[-1])
        print(f"\n✅ {ticker} latest close: {last_price:.2f}")
        print("📊 Forecast:")
        for i, p in enumerate(preds, start=1):
            change_pct = (p - last_price) / last_price * 100
            print(f"  Day {i}: {p:.2f}  ({change_pct:+.2f}%)")

    except Exception as e:
        print(f"❌ Error: {e}")

    input("\nPress Enter for next prediction...")
