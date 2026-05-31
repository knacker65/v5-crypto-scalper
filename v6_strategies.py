"""v6_strategies.py — three new alpha candidates for spot-only Binance.

The V5 strategies (RSI/BB/EMA/MACD-based) showed zero out-of-sample edge across
all timeframes and parameter sweeps. The V6 candidates target different edge
sources, all spot-only (no shorting, no leverage):

  A. Capitulation Reversion — buy >3% dumps below daily VWAP on volume spikes.
     Edge thesis: forced selling (liquidations, stops cascading) creates short-
     term dislocations that mean-revert toward VWAP over 4-24 hours.

  B. Pairs Rotation — long the non-BTC symbol whose log-ratio vs BTC is >2σ
     below its 30-day rolling mean. Long-only spot pairs trade.
     Edge thesis: correlations are mean-reverting in noise; extreme dispersions
     between highly-correlated alts revert. We position-size, never short.

  C. Trend Pullback — daily uptrend (price > 20-day SMA) + new 5-day high
     + 4h pullback to EMA21 + bullish reclaim. Target = 2x risk.
     Edge thesis: retail bots pile in on breakout bars (worst price); buying
     the pullback gets better R:R. Trends persist long enough to capture.

All three are vectorized — take FeaturePack + bar index, return Optional[Signal].
"""
from __future__ import annotations

from typing import Optional, Dict, Any
import numpy as np
import pandas as pd

from strategy_base import Signal, SignalDirection


# ---------------------------------------------------------------------------
# A. Capitulation Reversion
# ---------------------------------------------------------------------------

def capitulation_signal(fp, i: int, params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    """Buy when price dumps >drop_threshold below VWAP on >vol_spike_mult× volume,
    while StochRSI is just crossing back up from oversold.

    Target: TP1 halfway back to VWAP, TP2 at VWAP. SL just under the recent low.
    """
    p = params or {}
    drop_threshold = p.get('drop_threshold', 0.03)     # 3% below VWAP
    vol_spike_mult = p.get('vol_spike_mult', 2.5)      # 2.5× normal 1h volume
    stoch_cross_max = p.get('stoch_cross_max', 30.0)   # cross point must be <=30
    stoch_cross_floor = p.get('stoch_cross_floor', 20.0)
    atr_max_mult = p.get('atr_max_mult', 2.0)          # ATR must be < 2× recent avg (not black-swan)
    recent_low_lookback = int(p.get('recent_low_lookback', 10))
    sl_buffer = p.get('sl_buffer', 0.005)              # SL = recent_low * (1 - sl_buffer)
    tp1_frac = p.get('tp1_frac', 0.5)                  # TP1 = entry + tp1_frac * (vwap - entry)

    if i < 50:
        return None
    c = fp.df['close']; v = fp.df['volume']; l = fp.df['low']
    vwap = fp.vwap_50.iloc[i]
    if pd.isna(vwap) or vwap <= 0:
        return None
    price = float(c.iloc[i])

    # Drop condition
    if price >= vwap * (1 - drop_threshold):
        return None

    # Volume spike vs rolling 30-bar mean
    if i < 30: return None
    vol_mean_30 = float(v.iloc[i-30:i].mean())
    cur_vol = float(v.iloc[i])
    if vol_mean_30 <= 0 or cur_vol < vol_spike_mult * vol_mean_30:
        return None

    # StochRSI crossing up from oversold (must have been below floor on prior bar)
    k = fp.stoch_k.iloc[i]
    k_prev = fp.stoch_k.iloc[i-1]
    if pd.isna(k) or pd.isna(k_prev):
        return None
    if not (k_prev < stoch_cross_floor and k >= stoch_cross_floor and k <= stoch_cross_max):
        return None

    # ATR sanity — don't catch black-swan candles
    atr = fp.atr14.iloc[i]
    if pd.isna(atr) or atr <= 0:
        return None
    if i >= 50:
        atr_avg = float(fp.atr14.iloc[i-50:i].mean())
        if atr_avg > 0 and atr > atr_max_mult * atr_avg:
            return None

    entry = price
    recent_low = float(l.iloc[max(0, i-recent_low_lookback):i+1].min())
    sl = recent_low * (1 - sl_buffer)
    if sl >= entry:
        return None  # invalid SL

    # Targets: TP2 at VWAP, TP1 halfway back
    dist_to_vwap = float(vwap) - entry
    if dist_to_vwap <= 0:
        return None
    tp2 = float(vwap)
    tp1 = entry + dist_to_vwap * tp1_frac

    # RR sanity (we want >=1.5)
    risk = entry - sl
    reward = tp2 - entry
    if risk <= 0 or reward / risk < 1.5:
        return None

    drop_pct = (float(vwap) - price) / float(vwap)
    strength = min(1.0, 0.60 + 0.10 * min(1.0, drop_pct / drop_threshold))
    return Signal("Capitulation", "", SignalDirection.LONG, strength,
                   entry, sl, tp2, tp1, 0.5,
                   {'vwap': float(vwap),
                    'drop_pct': float(drop_pct),
                    'vol_mult': cur_vol / vol_mean_30,
                    'stoch_k': float(k)})


# ---------------------------------------------------------------------------
# B. Pairs Rotation (vs BTC reference)
# ---------------------------------------------------------------------------

def pairs_rotation_signal(fp, ref_fp, i: int, params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    """Long current symbol when log(asset/BTC) ratio is >sigma σ below its
    rolling mean. Spot-only — we're allocating MORE to the underperformer,
    not shorting BTC.

    Hold for hours-to-days; ATR-wider SL/TP to fit the longer horizon.
    """
    p = params or {}
    lookback = int(p.get('lookback_bars', 180))   # 30 days × 6 (4h bars/day)
    sigma_threshold = p.get('sigma', 2.0)
    sl_atr_mult = p.get('sl_atr_mult', 2.5)
    tp_atr_mult = p.get('tp_atr_mult', 5.0)
    min_rr = p.get('min_rr', 2.0)

    if i < lookback:
        return None
    ref_idx_target = fp.df.index[i]
    try:
        ref_i = int(ref_fp.df.index.get_loc(ref_idx_target))
    except KeyError:
        return None
    if ref_i < lookback:
        return None

    asset_close = fp.df['close'].iloc[i - lookback: i + 1].values
    ref_close = ref_fp.df['close'].iloc[ref_i - lookback: ref_i + 1].values
    if len(asset_close) != len(ref_close) or len(asset_close) < lookback // 2:
        return None
    if (asset_close <= 0).any() or (ref_close <= 0).any():
        return None

    ratio = np.log(asset_close / ref_close)
    mean = float(ratio.mean())
    std = float(ratio.std())
    if std <= 0:
        return None
    cur_z = (float(ratio[-1]) - mean) / std
    if cur_z >= -sigma_threshold:
        return None  # asset is not meaningfully underperforming BTC

    price = float(fp.df['close'].iloc[i])
    atr = fp.atr14.iloc[i]
    if pd.isna(atr) or atr <= 0:
        return None
    entry = price
    sl = entry - sl_atr_mult * float(atr)
    tp = entry + tp_atr_mult * float(atr)
    tp1 = entry + (tp - entry) * 0.5
    if sl >= entry:
        return None
    rr = (tp - entry) / (entry - sl)
    if rr < min_rr:
        return None

    z_overshoot = abs(cur_z) - sigma_threshold  # >=0
    strength = min(1.0, 0.60 + 0.10 * min(1.0, z_overshoot / 2.0))
    return Signal("PairsRotation", "", SignalDirection.LONG, strength,
                   entry, sl, tp, tp1, 0.5,
                   {'z_score': float(cur_z), 'ratio_mean': mean, 'ratio_std': std})


# ---------------------------------------------------------------------------
# C. Trend + Pullback
# ---------------------------------------------------------------------------

def trend_pullback_signal(fp, i: int, params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    """4h pullback long: macro uptrend (price > 120-bar SMA = ~20 days on 4h)
    + new 5-day high in recent 30 bars + pullback to within 1% of EMA21
    + bullish reclaim.

    Target: 2× risk.
    """
    p = params or {}
    macro_sma_period = int(p.get('macro_sma_period', 120))  # 20 days on 4h
    five_day_lookback = int(p.get('high_lookback_bars', 30))  # 5 days on 4h
    high_proximity = p.get('high_proximity_pct', 0.05)  # within 5% of recent high
    ema_proximity = p.get('ema_proximity_pct', 0.012)  # within 1.2% of EMA21
    target_rr = p.get('target_rr', 2.0)

    if i < macro_sma_period:
        return None
    c = fp.df['close']
    price = float(c.iloc[i])

    # Macro filter: above the 120-bar SMA
    macro_sma = float(c.iloc[i - macro_sma_period: i + 1].mean())
    if price <= macro_sma:
        return None

    # Recent strength: near a 5-day high
    recent_high = float(c.iloc[max(0, i - five_day_lookback): i + 1].max())
    if price < recent_high * (1 - high_proximity):
        return None

    # Pullback condition: current price within ema_proximity of EMA21
    ema21 = fp.ema21.iloc[i]
    if pd.isna(ema21):
        return None
    ema21 = float(ema21)
    if not (price >= ema21 * (1 - 0.002) and price <= ema21 * (1 + ema_proximity)):
        return None

    # Bullish confirmation on current bar
    o = float(fp.df['open'].iloc[i])
    if price <= o:
        return None
    # Previous bar should have made a lower low (the actual pullback wick)
    if i >= 1:
        prev_low = float(fp.df['low'].iloc[i - 1])
        prev_close = float(fp.df['close'].iloc[i - 1])
        if not (prev_low < ema21 * 1.002):  # touched/penetrated EMA on prior bar
            return None

    atr = fp.atr14.iloc[i]
    if pd.isna(atr) or atr <= 0:
        return None
    atr = float(atr)
    entry = price
    # Tight SL just under the EMA + buffer
    sl = ema21 * 0.985
    if sl >= entry:
        return None
    risk = entry - sl
    tp = entry + target_rr * risk
    tp1 = entry + 1.0 * risk

    strength = 0.65
    return Signal("TrendPullback", "", SignalDirection.LONG, strength,
                   entry, sl, tp, tp1, 0.5,
                   {'macro_sma': macro_sma, 'ema21': ema21,
                    'recent_high': recent_high, 'risk_pct': risk / entry})
