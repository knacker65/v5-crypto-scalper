import pandas as pd, numpy as np
from typing import Optional, Tuple

def calculate_rsi(close: pd.Series, period=14):
    if len(close) < period + 1: return None
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    loss = (-delta).clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = gain / (loss + 1e-10)
    return (100 - (100 / (1 + rs))).iloc[-1]

def rsi_series(close: pd.Series, period=14):
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    loss = (-delta).clip(lower=0).ewm(alpha=1/period, adjust=False, min_periods=period).mean()
    rs = gain / (loss + 1e-10)
    return 100 - (100 / (1 + rs))

def calculate_atr(high, low, close, period=14):
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def current_atr(high, low, close, period=14):
    atr = calculate_atr(high, low, close, period)
    return atr.iloc[-1] if not pd.isna(atr.iloc[-1]) else 0.0

def atr_percentile(high, low, close, atr_period=14, lookback=100):
    if len(close) < lookback: return 0.005, 50.0
    atr_pct = calculate_atr(high, low, close, atr_period) / close
    current = atr_pct.iloc[-1]
    hist = atr_pct.dropna().iloc[-lookback:]
    if len(hist) < 20: return current, 50.0
    return current, (hist <= current).mean() * 100

def bollinger_bands(close, period=20, std_dev=2.0):
    sma = close.rolling(period).mean()
    std = close.rolling(period).std()
    return sma + std_dev * std, sma, sma - std_dev * std

def bb_position(close, period=20, std_dev=2.0):
    upper, _, lower = bollinger_bands(close, period, std_dev)
    if upper.iloc[-1] == lower.iloc[-1]: return 0.5
    return (close.iloc[-1] - lower.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1])

def bb_width(close, period=20, std_dev=2.0):
    upper, mid, lower = bollinger_bands(close, period, std_dev)
    return (upper - lower) / (mid.replace(0, np.nan).fillna(1e-10))

def bb_width_percentile(close, lookback=100, period=20, std_dev=2.0):
    # Percentile rank of current BB width within `lookback` window. <30 = squeezed, >70 = expanded.
    w = bb_width(close, period, std_dev)
    if len(w.dropna()) < 20: return 50.0
    cur = w.iloc[-1]
    hist = w.dropna().iloc[-lookback:] if len(w.dropna()) >= lookback else w.dropna()
    if len(hist) < 5 or pd.isna(cur): return 50.0
    return float((hist <= cur).mean() * 100)

def keltner_channels(high, low, close, period=20, mult=1.5):
    sma = close.rolling(period).mean()
    atr = calculate_atr(high, low, close, period)
    return sma + mult * atr, sma, sma - mult * atr

def ttm_squeeze(high, low, close, bb_period=20, bb_std=2.0, kc_period=20, kc_mult=1.5):
    bb_upper, _, bb_lower = bollinger_bands(close, bb_period, bb_std)
    kc_upper, _, kc_lower = keltner_channels(high, low, close, kc_period, kc_mult)
    return (bb_lower > kc_lower) & (bb_upper < kc_upper)

def squeeze_duration(high, low, close, bb_period=20, bb_std=2.0, kc_period=20, kc_mult=1.5, end_idx=-1):
    # Count consecutive squeeze-True bars ending at end_idx (negative pandas index).
    # Use end_idx=-1 for current bar; end_idx=-2 to measure the squeeze that just ended.
    # Returns 0 if the bar at end_idx is not in squeeze.
    if len(close) < max(bb_period, kc_period) + 1: return 0
    sq = ttm_squeeze(high, low, close, bb_period, bb_std, kc_period, kc_mult)
    count, idx, n = 0, end_idx, len(sq)
    while abs(idx) <= n:
        v = sq.iloc[idx]
        if pd.isna(v) or not bool(v): break
        count += 1
        idx -= 1
    return count

def ema(close, span): return close.ewm(span=span, adjust=False).mean()

def ema_alignment(close, fast=9, medium=21):
    if len(close) < medium + 5: return 0
    ef, em, emp = ema(close, fast).iloc[-1], ema(close, medium).iloc[-1], ema(close, medium).iloc[-2]
    if ef > em and em > emp: return 1
    elif ef < em and em < emp: return -1
    return 0

def _adx_components(high, low, close, period=14):
    # Internal: returns (adx_series, plus_di_series, minus_di_series). Shared by calculate_adx + adx_slope.
    tr = pd.concat([high - low, (high - close.shift(1)).abs(), (low - close.shift(1)).abs()], axis=1).max(axis=1)
    plus_dm = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    plus_dm = pd.Series(np.where(plus_dm > minus_dm, plus_dm, 0), index=plus_dm.index)
    minus_dm = pd.Series(np.where(minus_dm > plus_dm, minus_dm, 0), index=minus_dm.index)
    atr_smooth = tr.ewm(alpha=1/period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/period, adjust=False).mean() / (atr_smooth + 1e-10)
    minus_di = 100 * minus_dm.ewm(alpha=1/period, adjust=False).mean() / (atr_smooth + 1e-10)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    adx = dx.ewm(alpha=1/period, adjust=False).mean()
    return adx, plus_di, minus_di

def calculate_adx(high, low, close, period=14):
    if len(close) < period * 2: return 20.0, 25.0, 25.0
    adx, plus_di, minus_di = _adx_components(high, low, close, period)
    return adx.iloc[-1], plus_di.iloc[-1], minus_di.iloc[-1]

def adx_slope(high, low, close, period=14, lookback=3):
    # Sign+magnitude of ADX delta over `lookback` bars.
    # >0 => trend strength building (favoured for breakouts/momentum entries)
    # <0 => trend strength fading (warns of exhaustion)
    if len(close) < period * 2 + lookback: return 0.0
    adx, _, _ = _adx_components(high, low, close, period)
    cur = adx.iloc[-1]
    prev = adx.iloc[-1 - lookback]
    if pd.isna(cur) or pd.isna(prev): return 0.0
    return float(cur - prev)

def volume_ratio(volume, lookback=20):
    if len(volume) < lookback: return 1.0
    return volume.iloc[-1] / (volume.iloc[-lookback:].mean() + 1e-10)

def macd(close, fast=12, slow=26, signal=9):
    ef, es = ema(close, fast), ema(close, slow)
    ml = ef - es
    sl = ml.ewm(span=signal, adjust=False).mean()
    return pd.DataFrame({'macd': ml, 'signal': sl, 'histogram': ml - sl})

def macd_histogram_acceleration(close, fast=12, slow=26, signal=9):
    # Discrete 2nd derivative of MACD histogram: h''(t) ≈ h(t) - 2*h(t-1) + h(t-2).
    # >0 => momentum still accelerating (favoured for momentum entries)
    # <0 => momentum decelerating (early reversal warning)
    if len(close) < slow + signal + 3: return 0.0
    h = macd(close, fast, slow, signal)['histogram']
    if len(h) < 3 or pd.isna(h.iloc[-1]) or pd.isna(h.iloc[-2]) or pd.isna(h.iloc[-3]):
        return 0.0
    return float(h.iloc[-1] - 2 * h.iloc[-2] + h.iloc[-3])

def stochastic_rsi(close, period=14, k_period=3, d_period=3):
    rsi = rsi_series(close, period)
    rsi_min = rsi.rolling(period).min()
    rsi_max = rsi.rolling(period).max()
    stoch_rsi = (rsi - rsi_min) / (rsi_max - rsi_min + 1e-10)
    k = stoch_rsi.rolling(k_period).mean() * 100
    d = k.rolling(d_period).mean()
    return k.iloc[-1], d.iloc[-1]

def fractal_levels(high, low, lookback=5):
    if len(high) < lookback * 2 + 1: return None, None
    mid = len(high) - lookback - 1
    is_support = all(low.iloc[mid] <= low.iloc[mid - i] for i in range(1, lookback + 1)) and all(low.iloc[mid] <= low.iloc[mid + i] for i in range(1, lookback + 1))
    is_resistance = all(high.iloc[mid] >= high.iloc[mid - i] for i in range(1, lookback + 1)) and all(high.iloc[mid] >= high.iloc[mid + i] for i in range(1, lookback + 1))
    s = low.iloc[mid] if is_support else None
    r = high.iloc[mid] if is_resistance else None
    return s, r

def vwap(high, low, close, volume, lookback=50):
    if len(close) < lookback: return close.iloc[-1]
    h, l, c, v = high.iloc[-lookback:], low.iloc[-lookback:], close.iloc[-lookback:], volume.iloc[-lookback:]
    typical_price = (h + l + c) / 3
    return (typical_price * v).sum() / (v.sum() + 1e-10)

def chandelier_exit(high, entry_price, current_atr, mult=2.5):
    return entry_price + (current_atr * mult) # For Long trailing stop based on entry/ATR

def current_spread_pct(high, low, close):
    if len(close) == 0: return 0.0
    return (high.iloc[-1] - low.iloc[-1]) / close.iloc[-1]


# -------------------------------------------------------------------------
# Phase 2 feature-engineering helpers — used by the AI FeatureBuilder.
# -------------------------------------------------------------------------

def lagged_returns(close, lags=(1, 3, 5, 10)):
    # Returns a dict {f"ret_{lag}": pct_change_over_lag_bars}. Uses last value of pct_change(lag).
    out = {}
    pc = close.pct_change(periods=1)
    for lag in lags:
        pc_lag = close.pct_change(periods=lag)
        v = pc_lag.iloc[-1] if len(pc_lag) >= lag + 1 else 0.0
        out[f"ret_{lag}"] = 0.0 if pd.isna(v) else float(v)
    return out

def volume_ewm_decay(volume, halflife=10):
    # EWM-decayed average of recent volume (heavier weight on recent bars).
    # Useful as a baseline against which volume spikes are measured.
    if len(volume) < 2: return float(volume.iloc[-1]) if len(volume) else 0.0
    return float(volume.ewm(halflife=halflife, adjust=False).mean().iloc[-1])

def high_low_spread_norm(high, low, close, lookback=20):
    # Current (high-low)/close vs its rolling mean — captures relative bar range.
    # >1 means current bar is wider than average; <1 narrower.
    spread = (high - low) / (close + 1e-10)
    if len(spread.dropna()) < lookback: return 1.0
    cur = spread.iloc[-1]
    avg = spread.iloc[-lookback:].mean()
    return float(cur / (avg + 1e-10))

def cross_asset_leadlag(leader_close, asset_close, lag=1, lookback=20):
    # Correlation of leader[t-lag] with asset[t] over `lookback` recent bars.
    # Captures e.g. BTC leading ETH by `lag` 5m bars.
    if len(leader_close) < lookback + lag or len(asset_close) < lookback + lag: return 0.0
    leader_ret = leader_close.pct_change().shift(lag).iloc[-lookback:]
    asset_ret = asset_close.pct_change().iloc[-lookback:]
    if leader_ret.isna().all() or asset_ret.isna().all(): return 0.0
    c = leader_ret.corr(asset_ret)
    return 0.0 if pd.isna(c) else float(c)


# -------------------------------------------------------------------------
# Volume-weighted price clusters — POC-style high-traded-volume nodes.
# -------------------------------------------------------------------------

def volume_weighted_nodes(high, low, close, volume, bins=30, lookback=200, top_k=3):
    # Histogram of bars by typical-price, weighted by their volume.
    # Returns the `top_k` price levels with the highest summed volume.
    # These act as "magnets" — strong support if approached from above, resistance from below.
    if len(close) < 20:
        return []
    n = min(lookback, len(close))
    h = high.iloc[-n:].values
    l = low.iloc[-n:].values
    c = close.iloc[-n:].values
    v = volume.iloc[-n:].values
    tp = (h + l + c) / 3.0
    lo, hi = float(tp.min()), float(tp.max())
    if hi <= lo:
        return [float(close.iloc[-1])]
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.searchsorted(edges, tp, side='right') - 1, 0, bins - 1)
    vol_per_bin = np.zeros(bins)
    for b, vol in zip(idx, v):
        vol_per_bin[b] += vol
    top = np.argsort(vol_per_bin)[-top_k:][::-1]
    return [float((edges[b] + edges[b + 1]) / 2.0) for b in top]


# -------------------------------------------------------------------------
# Multi-scale fractal helpers and divergence detection.
# -------------------------------------------------------------------------

def fractal_levels_multi(high, low, lookbacks=(5, 8, 13)):
    # Collect supports + resistances across multiple fractal widths.
    # Wider fractals are stronger / more meaningful.
    supports, resistances = [], []
    for lb in lookbacks:
        s, r = fractal_levels(high, low, lb)
        if s is not None: supports.append((s, lb))
        if r is not None: resistances.append((r, lb))
    return supports, resistances

def stoch_rsi_series(close, period=14, k_period=3, d_period=3):
    # Returns (k_series, d_series) — useful for divergence detection across recent bars.
    rsi = rsi_series(close, period)
    rsi_min = rsi.rolling(period).min()
    rsi_max = rsi.rolling(period).max()
    stoch = (rsi - rsi_min) / (rsi_max - rsi_min + 1e-10)
    k = stoch.rolling(k_period).mean() * 100
    d = k.rolling(d_period).mean()
    return k, d

def bullish_divergence(price, oscillator, lookback=10):
    # Bullish divergence: price prints a lower low while oscillator prints a higher low.
    # Signal of weakening downward momentum — favoured by mean-reversion entries.
    if len(price) < lookback + 2 or len(oscillator) < lookback + 2: return False
    p = price.iloc[-lookback:]
    o = oscillator.iloc[-lookback:]
    if p.isna().any() or o.isna().any(): return False
    p_low_idx = int(np.argmin(p.values))
    o_low_idx = int(np.argmin(o.values))
    # Require lows to be separated by at least 2 bars
    if abs(p_low_idx - o_low_idx) < 2: return False
    # price low is older than oscillator low (oscillator made higher low later)
    if p_low_idx < o_low_idx:
        return float(p.iloc[-1]) < float(p.iloc[p_low_idx]) * 1.001 and float(o.iloc[-1]) > float(o.iloc[p_low_idx])
    return False

def bearish_divergence(price, oscillator, lookback=10):
    # Bearish divergence: price prints a higher high while oscillator prints a lower high.
    # Signal of weakening upward momentum — favoured by momentum exhaustion blocks.
    if len(price) < lookback + 2 or len(oscillator) < lookback + 2: return False
    p = price.iloc[-lookback:]
    o = oscillator.iloc[-lookback:]
    if p.isna().any() or o.isna().any(): return False
    p_high_idx = int(np.argmax(p.values))
    o_high_idx = int(np.argmax(o.values))
    if abs(p_high_idx - o_high_idx) < 2: return False
    if p_high_idx < o_high_idx:
        return float(p.iloc[-1]) > float(p.iloc[p_high_idx]) * 0.999 and float(o.iloc[-1]) < float(o.iloc[p_high_idx])
    return False

def vwap_distance_score(close, vwap_value, atr_value):
    # How many ATRs below VWAP is current price? Used by mean-reversion as a deep-discount measure.
    # >0.8 -> price is meaningfully below VWAP; long entry preferred from this dislocation.
    if atr_value <= 0 or pd.isna(vwap_value) or pd.isna(atr_value): return 0.0
    return float((vwap_value - close.iloc[-1]) / atr_value)


# -------------------------------------------------------------------------
# Candlestick patterns used by S/R confirmation.
# -------------------------------------------------------------------------

def hammer_pattern(o, h, l, c):
    if len(c) < 1: return False
    body = abs(c.iloc[-1] - o.iloc[-1])
    lower = min(o.iloc[-1], c.iloc[-1]) - l.iloc[-1]
    upper = h.iloc[-1] - max(o.iloc[-1], c.iloc[-1])
    return body > 0 and lower >= body * 2 and upper <= body * 0.5