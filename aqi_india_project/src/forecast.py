"""Module 6 - next-day AQI forecasting with chronological train/test split."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MIN_DAYS = 500
SMALL_GAP = 5   # holes up to this many days are interpolated; longer ones stay empty


def daily_series(city_df: pd.DataFrame) -> pd.Series:
    """One value per calendar day. Rows whose inputs fall inside a long hole are later dropped, never invented."""
    s = city_df.dropna(subset=["AQI"]).drop_duplicates("Date").set_index("Date")["AQI"].sort_index().asfreq("D")
    hole = s.isna()
    length = hole.groupby((~hole).cumsum()).transform("sum")
    return s.interpolate(limit_area="inside").mask(hole & (length > SMALL_GAP))


def make_frame(city_df: pd.DataFrame, keep_last: bool = False) -> pd.DataFrame:
    s = daily_series(city_df)
    f = pd.DataFrame({"AQI": s})
    for k in (1, 2, 3, 7): f[f"lag{k}"] = s.shift(k - 1)
    f["roll7"] = s.rolling(7).mean()
    doy = f.index.dayofyear
    f["sin"], f["cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    f["target"] = s.shift(-1)          # predict tomorrow from information up to today
    return f.dropna(subset=[c for c in f.columns if c != "target"]) if keep_last else f.dropna()


def models():
    return [("Linear Regression", LinearRegression()),
            ("Random Forest", RandomForestRegressor(200, min_samples_leaf=3, n_jobs=-1, random_state=42))]


def evaluate(city_df: pd.DataFrame, test_frac: float = 0.2):
    f = make_frame(city_df)
    if len(f) < MIN_DAYS: return None
    feats = [c for c in f.columns if c not in ("AQI", "target")]
    cut = int(len(f) * (1 - test_frac))
    tr, te = f.iloc[:cut], f.iloc[cut:]
    preds = {"Persistence (today = tomorrow)": te["AQI"].values, "7-day moving average": te["roll7"].values}
    for name, m in models():
        m.fit(tr[feats], tr["target"]); preds[name] = m.predict(te[feats])
    rows = [{"Model": n, "MAE": mean_absolute_error(te["target"], p),
             "RMSE": mean_squared_error(te["target"], p) ** 0.5, "R2": r2_score(te["target"], p)}
            for n, p in preds.items()]
    out = pd.DataFrame(preds, index=te.index); out.insert(0, "Actual", te["target"].values)
    return pd.DataFrame(rows).round(3), out, len(tr), len(te)


def next_day(city_df: pd.DataFrame):
    """Fit Linear Regression on the whole recent segment and estimate the day after the last observation."""
    f = make_frame(city_df, keep_last=True)
    if len(f) < MIN_DAYS: return None
    feats = [c for c in f.columns if c not in ("AQI", "target")]
    train = f.dropna(subset=["target"])
    m = LinearRegression().fit(train[feats], train["target"])
    last = f.iloc[[-1]]
    return f.index[-1], float(last["AQI"].iloc[0]), float(np.clip(m.predict(last[feats])[0], 0, 500))
