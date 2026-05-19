import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from feature_pipeline import create_features

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/stock_data.csv")

df = create_features(df)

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

data = df[features].values

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(data)

sequence_length = 60

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(scaled_data[i - sequence_length : i])
    y.append(scaled_data[i][0])

X = np.array(X)
y = np.array(y)

model = Sequential()

model.add(LSTM(64, return_sequences=True, input_shape=(X.shape[1], X.shape[2])))
model.add(Dropout(0.2))

model.add(LSTM(64))
model.add(Dropout(0.2))

model.add(Dense(32, activation="relu"))
model.add(Dense(1))

model.compile(optimizer="adam", loss="mse")

model.fit(X, y, epochs=10, batch_size=32, validation_split=0.1)

model.save("models/lstm_model.keras")

joblib.dump(scaler, "models/scaler.save")

print("Model trained and saved")
