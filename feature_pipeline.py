def create_features(df):
    df["returns"] = df["close"].pct_change()

    df["momentum"] = df["close"] - df["close"].shift(5)

    df["rolling_volatility"] = df["returns"].rolling(10).std()

    df["volume_change"] = df["volume"].pct_change()

    df["price_acceleration"] = df["momentum"].diff()

    df["bb_middle"] = df["close"].rolling(20).mean()

    std = df["close"].rolling(20).std()

    df["bb_upper"] = df["bb_middle"] + 2 * std
    df["bb_lower"] = df["bb_middle"] - 2 * std

    df.dropna(inplace=True)

    return df
