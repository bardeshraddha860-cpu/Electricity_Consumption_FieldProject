"""
prediction.py
-------------
Monthly electricity forecasting.

forecast_next() tries several models, tests each one on the most recent months
(walk-forward backtest: predict month i using only months before i) and uses the
model with the lowest MAE. It also reports RMSE and MAPE for every model.

Temperature: if the CSV has a Temperature_C column, a "Ridge + temperature" model is
added. Future temperature is not known, so the average temperature of that calendar
month in the history is used.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge


# ---------------------------------------------------------------- helpers
def _climatology(temp, months):
    """Average temperature of each calendar month in `temp` (fallback: overall mean)."""
    by_month = temp.groupby(temp.index.month).mean()
    overall = float(temp.mean())
    return [float(by_month.get(m, overall)) for m in months]


def _onehot(months):
    out = np.zeros((len(months), 12))
    for i, m in enumerate(months):
        out[i, m - 1] = 1
    return out


def _future_periods(s, steps):
    return [s.index[-1] + (i + 1) for i in range(steps)]


# ---------------------------------------------------------------- models
# every model: fn(s, steps, temp) -> list of floats ; temp = monthly temperature Series or None
def _moving_average(s, steps, temp=None):
    return [float(s.iloc[-3:].mean())] * steps


def _linear_trend(s, steps, temp=None):
    y = s.values[-12:].astype(float)
    slope, intercept = np.polyfit(np.arange(len(y)), y, 1)
    return [max(0.0, intercept + slope * (len(y) + i)) for i in range(steps)]


def _seasonal_naive(s, steps, temp=None):
    """Same month last year x recent growth ratio (needs >= 13 months)."""
    n = len(s)
    w = min(3, n - 12)
    recent = s.iloc[-w:].mean()
    before = s.iloc[n - w - 12: n - 12].mean()
    ratio = float(np.clip(recent / before, 0.7, 1.3)) if before > 0 else 1.0
    return [float(s.iloc[n - 12 + i]) * ratio for i in range(steps)]


def _ridge_trend_season(s, steps, temp=None):
    n = len(s)
    t = np.arange(n) / n
    X = np.column_stack([t, _onehot([p.month for p in s.index])])
    model = Ridge(alpha=0.5).fit(X, s.values.astype(float))
    future = _future_periods(s, steps)
    tf = np.arange(n, n + steps) / n
    Xf = np.column_stack([tf, _onehot([p.month for p in future])])
    return [max(0.0, float(v)) for v in model.predict(Xf)]


def _ridge_temperature(s, steps, temp=None):
    """Trend + month + temperature (future temperature = historical monthly average)."""
    n = len(s)
    mu, sd = float(temp.mean()), float(temp.std()) or 1.0
    t = np.arange(n) / n
    X = np.column_stack([t, (temp.values - mu) / sd, _onehot([p.month for p in s.index])])
    model = Ridge(alpha=0.5).fit(X, s.values.astype(float))
    future = _future_periods(s, steps)
    ft = (np.array(_climatology(temp, [p.month for p in future])) - mu) / sd
    tf = np.arange(n, n + steps) / n
    Xf = np.column_stack([tf, ft, _onehot([p.month for p in future])])
    return [max(0.0, float(v)) for v in model.predict(Xf)]


def _random_forest(s, steps, temp=None):
    """Random forest on month-of-year (sin/cos) + trend. Needs >= 18 months."""
    def feats(periods, positions, n):
        m = np.array([p.month for p in periods])
        return np.column_stack([np.asarray(positions) / n,
                                np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12)])
    n = len(s)
    model = RandomForestRegressor(n_estimators=150, random_state=0, min_samples_leaf=1)
    model.fit(feats(s.index, range(n), n), s.values.astype(float))
    future = _future_periods(s, steps)
    return [max(0.0, float(v)) for v in model.predict(feats(future, range(n, n + steps), n))]


# (name, min training months, needs temperature, function)
MODELS = [
    ("Moving average (3 months)", 3, False, _moving_average),
    ("Linear trend", 4, False, _linear_trend),
    ("Seasonal naive + growth", 13, False, _seasonal_naive),
    ("Ridge regression (trend + season)", 15, False, _ridge_trend_season),
    ("Ridge + temperature", 15, True, _ridge_temperature),
    ("Random forest (season)", 18, False, _random_forest),
]


# ---------------------------------------------------------------- evaluation
def _backtest(s, temp):
    """Walk-forward 1-step-ahead errors for every model that has enough data."""
    n = len(s)
    k = min(4, n // 3)
    out = []
    for name, min_len, needs_temp, fn in MODELS:
        if needs_temp and temp is None:
            continue
        errs, pcts = [], []
        for i in range(n - k, n):
            if i < min_len:
                continue
            try:
                t_train = temp.iloc[:i] if temp is not None else None
                p = fn(s.iloc[:i], 1, t_train)[0]
                actual = float(s.iloc[i])
                errs.append(p - actual)
                if actual > 0:
                    pcts.append(abs(p - actual) / actual * 100)
            except Exception:
                continue
        if errs:
            e = np.array(errs)
            out.append({"name": name, "fn": fn, "mae": float(np.abs(e).mean()),
                        "rmse": float(np.sqrt((e ** 2).mean())),
                        "mape": float(np.mean(pcts)) if pcts else None,
                        "needs_temp": needs_temp})
    return out


def temperature_effect(s, temp):
    """How usage changes with temperature (simple linear fit on monthly data)."""
    if temp is None or len(s) < 6 or float(temp.std()) == 0 or float(s.std()) == 0:
        return None
    x, y = temp.values.astype(float), s.values.astype(float)
    slope, _ = np.polyfit(x, y, 1)
    corr = float(np.corrcoef(x, y)[0, 1])
    return {
        "correlation": round(corr, 2),
        "kwh_per_degree": round(float(slope), 1),
        "pct_per_degree": round(float(slope) / float(y.mean()) * 100, 2) if y.mean() else None,
        "months": int(len(s)),
    }


def forecast_next(s, steps=3, temp=None):
    """
    s    : monthly usage, pandas Series with PeriodIndex('M') and no gaps
    temp : monthly average temperature aligned to s (same index) or None
    Returns dict: model, mae, candidates[{name,mae,rmse,mape,selected}], forecast[...], note,
                  temperature (effect dict or None), uses_temperature (bool)
    """
    s = s.astype(float)
    if temp is not None:
        temp = temp.reindex(s.index).interpolate(limit_direction="both")
        if temp.isna().any():
            temp = None
    n = len(s)
    future = _future_periods(s, steps)
    note, mae, candidates, uses_temp = None, None, [], False

    if n < 3:
        values, name = [float(s.mean())] * steps, "Average (very little data)"
        note = "Only %d month(s) of data. Upload 12+ months for a reliable forecast." % n
    else:
        results = _backtest(s, temp)
        if results:
            best = min(results, key=lambda r: r["mae"])
            values = best["fn"](s, steps, temp)
            name, mae, uses_temp = best["name"], best["mae"], best["needs_temp"]
            candidates = [{
                "name": r["name"], "mae": round(r["mae"], 1), "rmse": round(r["rmse"], 1),
                "mape": None if r["mape"] is None else round(r["mape"], 2),
                "selected": r is best,
            } for r in results]
        else:
            values, name = _moving_average(s, steps), MODELS[0][0]
        if n < 12:
            note = "Less than 12 months of data: seasonal pattern can not be learned yet."

    band = (mae * 1.25) if mae is not None else float(s.mean()) * 0.15
    forecast = []
    for p, v in zip(future, values):
        v = max(float(v), 0.0)
        forecast.append({
            "month": str(p), "label": p.strftime("%b %Y"), "units": round(v, 1),
            "low": round(max(v - band, 0.0), 1), "high": round(v + band, 1),
        })
    return {"model": name, "mae": None if mae is None else round(mae, 1),
            "candidates": candidates, "forecast": forecast, "note": note,
            "temperature": temperature_effect(s, temp), "uses_temperature": uses_temp}
