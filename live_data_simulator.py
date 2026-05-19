import numpy as np


class LiveMarketSimulator:

    def __init__(self, start_price=150):
        self.price = start_price

    def generate_tick(self):

        drift = np.random.normal(0, 0.2)

        shock = np.random.normal(0, 1)

        self.price = max(1, self.price + drift + shock)

        tick = {
            "close": self.price,
            "volume": int(np.random.normal(1000000, 200000)),
            "sentiment": np.clip(np.random.normal(0, 1), -1, 1),
            "news_impact": np.clip(np.random.normal(0, 1), -1, 1),
            "volatility": abs(np.random.normal(1, 0.5)),
            "rsi": np.random.uniform(30, 70),
            "macd": np.random.normal(0, 1),
            "momentum": np.random.normal(0, 1),
            "rolling_volatility": abs(np.random.normal(1, 0.2)),
        }

        return tick
