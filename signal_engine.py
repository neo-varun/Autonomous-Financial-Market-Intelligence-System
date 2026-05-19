def generate_signal(current_price, predicted_price):

    diff_percent = ((predicted_price - current_price) / current_price) * 100

    if diff_percent > 1:
        signal = "BUY"

    elif diff_percent < -1:
        signal = "SELL"

    else:
        signal = "HOLD"

    confidence = min(abs(diff_percent) * 10, 100)

    return {
        "signal": signal,
        "confidence": round(confidence, 2),
        "predicted_move": round(diff_percent, 2),
    }
