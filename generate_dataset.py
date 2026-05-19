import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

os.makedirs("data", exist_ok=True)

np.random.seed(42)

rows = 5000
base_price = 150.0

timestamps = [datetime.now() - timedelta(minutes=rows - i) for i in range(rows)]

prices = []
volumes = []
sentiments = []
news_impacts = []
volatility = []

price = base_price

for i in range(rows):
    regime = np.random.choice(
        ["bull", "bear", "sideways", "volatile"], p=[0.35, 0.25, 0.25, 0.15]
    )

    if regime == "bull":
        drift = 0.08
        shock = np.random.normal(0, 0.5)

    elif regime == "bear":
        drift = -0.08
        shock = np.random.normal(0, 0.5)

    elif regime == "volatile":
        drift = 0
        shock = np.random.normal(0, 2)

    else:
        drift = 0
        shock = np.random.normal(0, 0.3)

    price = max(5, price + drift + shock)

    open_price = price + np.random.normal(0, 0.4)
    close_price = price + np.random.normal(0, 0.4)

    high_price = max(open_price, close_price) + abs(np.random.normal(0, 0.5))
    low_price = min(open_price, close_price) - abs(np.random.normal(0, 0.5))

    volume = int(np.random.normal(1000000, 200000))
    sentiment = np.clip(np.random.normal(0, 1), -1, 1)
    news = np.clip(np.random.normal(0, 1), -1, 1)

    vol = abs(high_price - low_price)

    prices.append([open_price, high_price, low_price, close_price])
    volumes.append(volume)
    sentiments.append(sentiment)
    news_impacts.append(news)
    volatility.append(vol)

df = pd.DataFrame(prices, columns=["open", "high", "low", "close"])

df["timestamp"] = timestamps
df["volume"] = volumes
df["sentiment"] = sentiments
df["news_impact"] = news_impacts
df["volatility"] = volatility

df["sma_10"] = df["close"].rolling(10).mean()
df["ema_10"] = df["close"].ewm(span=10).mean()

delta = df["close"].diff()

gain = (delta.where(delta > 0, 0)).rolling(14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(14).mean()

rs = gain / (loss + 1e-9)

df["rsi"] = 100 - (100 / (1 + rs))

ema12 = df["close"].ewm(span=12).mean()
ema26 = df["close"].ewm(span=26).mean()

df["macd"] = ema12 - ema26

df["target_price"] = df["close"].shift(-1)

df.dropna(inplace=True)

df.to_csv("data/stock_data.csv", index=False)

print(df.head())
print("Dataset saved to stock_data.csv")
