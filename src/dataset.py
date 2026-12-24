"""Features, label and chronological split shared by training and pipeline evaluation.

Signal: daily Netflix OHLCV history.
Label (`high_volatility`): realised volatility over the NEXT 5 trading days exceeds the
trailing 20-day volatility, i.e. "volatility is about to expand". The label is relative,
so it stays balanced across calm and turbulent regimes (a fixed threshold did not).
"""

import numpy as np
import pandas as pd

FEATURES = ["ret_1d", "ret_5d", "vol_5d_rel", "vol_20d_rel", "range_1d_rel", "abs_ret_rel", "vol_chg"]
CLASSES = ["normal", "high_volatility"]
TEST_FRACTION = 0.2


def build(path):
    d = pd.read_csv(path, parse_dates=["Date"]).sort_values("Date")
    d = d[d["Date"] >= "2005-01-01"].reset_index(drop=True)  # drop illiquid early years
    r = np.log(d["Close"]).diff()
    v20 = r.rolling(20).std()
    X = pd.DataFrame({
        "ret_1d": r,
        "ret_5d": np.log(d["Close"]).diff(5),
        "vol_5d_rel": r.rolling(5).std() / v20,
        "vol_20d_rel": v20 / r.rolling(250).std(),
        "range_1d_rel": ((d["High"] - d["Low"]) / d["Close"]) / v20,
        "abs_ret_rel": r.abs() / v20,
        "vol_chg": np.log(d["Volume"] / d["Volume"].rolling(20).mean()),
    })
    fwd = r[::-1].rolling(5).std()[::-1].shift(-1)  # std of days t+1..t+5
    keep = X.notna().all(axis=1) & fwd.notna() & v20.notna()
    return X[keep].reset_index(drop=True), (fwd[keep] > v20[keep]).astype(int).reset_index(drop=True)


def split_stock(path):
    """Chronological split: train on the past, test on the most recent 20% (no shuffling)."""
    X, y = build(path)
    n = int(len(X) * (1 - TEST_FRACTION))
    return X[:n], X[n:], y[:n], y[n:]
