import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from keras.models import load_model
from live_data_simulator import LiveMarketSimulator
from signal_engine import generate_signal

st.set_page_config(layout="wide")

st.title("AI Trading Intelligence Dashboard")

model = load_model("models/lstm_model.keras", compile=False)

scaler = joblib.load("models/scaler.save")

simulator = LiveMarketSimulator()

if "market_data" not in st.session_state:
    st.session_state.market_data = []

placeholder = st.empty()

while True:

    tick = simulator.generate_tick()

    st.session_state.market_data.append(tick)

    df = pd.DataFrame(st.session_state.market_data)

    if len(df) > 100:
        df = df.tail(100)

    if len(df) >= 60:

        features = [
            "close",
            "volume",
            "sentiment",
            "news_impact",
            "volatility",
            "rsi",
            "macd",
            "momentum",
            "rolling_volatility",
        ]

        scaled = scaler.transform(df[features])

        sequence = scaled[-60:]

        X = np.expand_dims(sequence, axis=0)

        prediction = model.predict(X, verbose=0)

        predicted_price = scaler.inverse_transform(
            np.concatenate([prediction, np.zeros((1, len(features) - 1))], axis=1)
        )[0][0]

        current_price = df["close"].iloc[-1]

        signal_data = generate_signal(current_price, predicted_price)

        fig = go.Figure()

        fig.add_trace(go.Scatter(y=df["close"], mode="lines", name="Live Price"))

        fig.add_trace(
            go.Scatter(
                y=[predicted_price] * len(df), mode="lines", name="Predicted Price"
            )
        )

        with placeholder.container():

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Current Price", round(current_price, 2))

            col2.metric("Predicted Price", round(predicted_price, 2))

            col3.metric("Signal", signal_data["signal"])

            col4.metric("Confidence", f"{signal_data['confidence']}%")

            st.plotly_chart(fig, width="stretch")

            st.dataframe(df.tail(10))

    time.sleep(1)
