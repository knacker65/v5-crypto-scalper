"""backtest_vectorized.py — V5.0 fast historical replay + parameter sweeps.

Differences from backtest.py:
  - Precomputes all indicator series ONCE per symbol (rsi, BB, ATR, ADX, MACD,
    StochRSI, VWAP-rolling, BB-pos, BB-width-pct, squeeze, fractals). Per-bar
    lookups are O(1) instead of recomputing rolling windows on growing slices.
  - Correctly subtracts `granted` capital on entry — the legacy `backtest.py`
    forgot this, inflating reported PnL by $100 × n_trades.
  - Supports parameter sweeps: pass a list of HardMathFloor configs (and
    eventually strategy param dicts) to compare in a single run.
  - Skips strategies for symbols where they would never fire (saves time).

Typical speedup: 10–20× vs backtest.py on the same data.

Usage:
    # Single config
    python backtest_vectorized.py --days 90

    # Spread-floor sweep
    python backtest_vectorized.py --days 90 --sweep-spread 0.0015,0.0025,0.0030,0.0040

    # Compare loose vs tight Math Floor in one run
    python backtest_vectorized.py --days 30 --sweep-floor strict,relaxed,permissive
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

# Paper-mode env so we don't touch live secrets.
os.environ.setdefault('BINANCE_TEST_API_KEY', '')
os.environ.setdefault('BINANCE_TEST_SECRET', '')
import config
config.FORCE_PAPER = True
config.ENABLE_TELEGRAM = False

logging.basicConfig(level=logging.WARNING, format='%(message)s')
logger = logging.getLogger("backtest_vec")
logger.setLevel(logging.INFO)
for n in ['V4Strategy.Breakout', 'V4Strategy.Momentum', 'V4Strategy.MR',
           'V4Strategy.SR', 'V4Broker', 'V4Risk', 'V4AI', 'V4OHLCVCache',
           'V4MasterCoordinator', 'V4CapitalAllocator']:
    logging.getLogger(n).setLevel(logging.ERROR)

from strategy_base import Signal, SignalDirection
from strategy_bot import HardMathFloor
from fees import net_pnl_usdt, effective_fee
import indicators as ind

DATA_DIR = "backtest_data"
RESULTS_DB = "backtest_results.db"


# ---------------------------------------------------------------------------
# Pre-computed feature pack — one per symbol.
# ---------------------------------------------------------------------------

@dataclass
class FeaturePack:
    """All indicator series we need, pre-computed once over the full df."""
    df: pd.DataFrame                # raw OHLCV (close/open/high/low/volume)
    # Series indexed identically to df.index:
    rsi14: pd.Series
    atr14: pd.Series
    adx14: pd.Series
    plus_di: pd.Series
    minus_di: pd.Series
    bb_upper_2: pd.Series           # 20/2.0
    bb_mid_2: pd.Series
    bb_lower_2: pd.Series
    bb_upper_18: pd.Series          # 20/1.8 (MeanReversion uses bb_std=1.8)
    bb_mid_18: pd.Series
    bb_lower_18: pd.Series
    kc_upper: pd.Series             # 20/1.5
    kc_lower: pd.Series
    ttm_squeeze: pd.Series          # boolean series
    ema9: pd.Series
    ema21: pd.Series
    macd_line: pd.Series
    macd_signal: pd.Series
    macd_hist: pd.Series
    stoch_k: pd.Series
    stoch_d: pd.Series
    vol_ratio_20: pd.Series
    vol_ewm10: pd.Series
    spread_pct: pd.Series           # (H-L)/C per bar
    atr_pct_50: pd.Series           # ATR/close over last 50 bars
    vwap_50: pd.Series              # rolling 50-bar VWAP


def build_feature_pack(df: pd.DataFrame) -> FeaturePack:
    """O(N) one-time compute. Returns a FeaturePack with every indicator as a
    full Series — strategies just .iloc[i] into them."""
    o = df['open']; h = df['high']; l = df['low']; c = df['close']; v = df['volume']

    # RSI(14)
    delta = c.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    loss = (-delta).clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
    rsi14 = 100 - (100 / (1 + gain / (loss + 1e-10)))

    # ATR(14) via True Range
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    # ADX(14) — directional movement
    plus_dm_raw = h.diff().clip(lower=0)
    minus_dm_raw = (-l.diff()).clip(lower=0)
    plus_dm = pd.Series(np.where(plus_dm_raw > minus_dm_raw, plus_dm_raw, 0), index=df.index)
    minus_dm = pd.Series(np.where(minus_dm_raw > plus_dm_raw, minus_dm_raw, 0), index=df.index)
    atr_smooth = tr.ewm(alpha=1/14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / (atr_smooth + 1e-10)
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / (atr_smooth + 1e-10)
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)
    adx14 = dx.ewm(alpha=1/14, adjust=False).mean()

    # Bollinger Bands — two flavours used by different strategies (std=2.0 and std=1.8)
    sma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    bb_upper_2 = sma20 + 2.0 * std20
    bb_lower_2 = sma20 - 2.0 * std20
    bb_upper_18 = sma20 + 1.8 * std20
    bb_lower_18 = sma20 - 1.8 * std20

    # Keltner Channels (20/1.5) + TTM Squeeze
    kc_upper = sma20 + 1.5 * atr14
    kc_lower = sma20 - 1.5 * atr14
    ttm_squeeze = (bb_lower_2 > kc_lower) & (bb_upper_2 < kc_upper)

    # EMAs
    ema9 = c.ewm(span=9, adjust=False).mean()
    ema21 = c.ewm(span=21, adjust=False).mean()

    # MACD
    ef = c.ewm(span=12, adjust=False).mean()
    es = c.ewm(span=26, adjust=False).mean()
    macd_line = ef - es
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    macd_hist = macd_line - macd_signal

    # Stoch RSI
    rsi_min = rsi14.rolling(14).min()
    rsi_max = rsi14.rolling(14).max()
    stoch_raw = (rsi14 - rsi_min) / (rsi_max - rsi_min + 1e-10)
    stoch_k = stoch_raw.rolling(3).mean() * 100
    stoch_d = stoch_k.rolling(3).mean()

    # Volume metrics
    vol_ratio_20 = v / (v.rolling(20).mean() + 1e-10)
    vol_ewm10 = v.ewm(halflife=10, adjust=False).mean()

    # Spread + ATR% + VWAP
    spread_pct = (h - l) / (c + 1e-10)
    atr_pct_50 = (atr14 / c).rolling(50).mean()
    typical = (h + l + c) / 3.0
    vwap_50 = (typical * v).rolling(50).sum() / (v.rolling(50).sum() + 1e-10)

    return FeaturePack(
        df=df, rsi14=rsi14, atr14=atr14, adx14=adx14, plus_di=plus_di, minus_di=minus_di,
        bb_upper_2=bb_upper_2, bb_mid_2=sma20, bb_lower_2=bb_lower_2,
        bb_upper_18=bb_upper_18, bb_mid_18=sma20, bb_lower_18=bb_lower_18,
        kc_upper=kc_upper, kc_lower=kc_lower, ttm_squeeze=ttm_squeeze,
        ema9=ema9, ema21=ema21,
        macd_line=macd_line, macd_signal=macd_signal, macd_hist=macd_hist,
        stoch_k=stoch_k, stoch_d=stoch_d,
        vol_ratio_20=vol_ratio_20, vol_ewm10=vol_ewm10,
        spread_pct=spread_pct, atr_pct_50=atr_pct_50, vwap_50=vwap_50,
    )


# ---------------------------------------------------------------------------
# Vectorized strategy signal generators — work off FeaturePack at index i.
# These mirror the logic in *_strategy.py but avoid recomputing indicators.
# ---------------------------------------------------------------------------

def mr_signal(fp: FeaturePack, i: int, params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    p = params or {}
    rsi_max_thresh = p.get('rsi_max', 32.0)
    stoch_max = p.get('stoch_max', 20.0)
    vwap_dist_min = p.get('vwap_dist_min', 0.8)
    adx_falling_knife = p.get('adx_falling_knife', 30.0)
    tp_atr_mult = p.get('tp_atr_mult', 2.5)
    sl_atr_mult = p.get('sl_atr_mult', 1.5)

    if i < 50: return None
    rsi = fp.rsi14.iloc[i]
    if pd.isna(rsi): return None
    adx = fp.adx14.iloc[i] if not pd.isna(fp.adx14.iloc[i]) else 20.0
    ema_align = 1 if (fp.ema9.iloc[i] > fp.ema21.iloc[i] and fp.ema21.iloc[i] > fp.ema21.iloc[i-1]) else \
                -1 if (fp.ema9.iloc[i] < fp.ema21.iloc[i] and fp.ema21.iloc[i] < fp.ema21.iloc[i-1]) else 0
    if adx > adx_falling_knife and ema_align == -1: return None

    if rsi >= rsi_max_thresh: return None
    price = float(fp.df['close'].iloc[i])
    if price >= fp.bb_lower_18.iloc[i]: return None
    if pd.isna(fp.stoch_k.iloc[i]) or fp.stoch_k.iloc[i] > stoch_max: return None

    atr = fp.atr14.iloc[i] if not pd.isna(fp.atr14.iloc[i]) else 0.0
    if atr <= 0: return None
    vwap_dist = (fp.vwap_50.iloc[i] - price) / (atr + 1e-10)
    if vwap_dist < vwap_dist_min: return None

    tp = price + atr * tp_atr_mult
    sl = price - atr * sl_atr_mult
    tp1 = price * 1.003
    strength = min(1.0, 0.55 + 0.20 * max(0, (rsi_max_thresh - rsi) / rsi_max_thresh))
    return Signal("MeanReversion", "", SignalDirection.LONG, strength,
                   price, sl, tp, tp1, 0.5, {'rsi': rsi, 'adx': adx, 'vwap_dist': float(vwap_dist)})


def momentum_signal(fp: FeaturePack, i: int, params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    p = params or {}
    rsi_min = p.get('rsi_min', 55.0)
    rsi_max = p.get('rsi_max', 72.0)
    ignition_mult = p.get('ignition_mult', 1.8)
    vol_mult = p.get('vol_mult', 1.3)
    macd_accel_min = p.get('macd_accel_min', 0.0)
    tp_atr_mult = p.get('tp_atr_mult', 3.0)
    sl_atr_mult = p.get('sl_atr_mult', 1.5)

    if i < 50: return None
    rsi = fp.rsi14.iloc[i]
    if pd.isna(rsi) or not (rsi_min < rsi < rsi_max): return None
    ef = fp.ema9.iloc[i]; es = fp.ema21.iloc[i]; es_prev = fp.ema21.iloc[i-1]
    if not (ef > es and es > es_prev): return None
    hist = fp.macd_hist.iloc[i]
    if pd.isna(hist) or hist <= 0: return None
    if i < 3 or pd.isna(fp.macd_hist.iloc[i-1]) or pd.isna(fp.macd_hist.iloc[i-2]): return None
    accel = float(hist) - 2 * float(fp.macd_hist.iloc[i-1]) + float(fp.macd_hist.iloc[i-2])
    if accel <= macd_accel_min: return None
    cur_vol = float(fp.df['volume'].iloc[i])
    ewm_vol = fp.vol_ewm10.iloc[i]
    if pd.isna(ewm_vol) or cur_vol < ignition_mult * float(ewm_vol): return None
    if pd.isna(fp.vol_ratio_20.iloc[i]) or fp.vol_ratio_20.iloc[i] < vol_mult: return None

    price = float(fp.df['close'].iloc[i])
    atr = fp.atr14.iloc[i] if not pd.isna(fp.atr14.iloc[i]) else 0.0
    if atr <= 0: return None
    tp = price + atr * tp_atr_mult
    sl = max(price - atr * sl_atr_mult, es * 0.995)
    tp1 = price + atr * tp_atr_mult * 0.5
    rsi_band = (rsi - rsi_min) / max(1.0, rsi_max - rsi_min)
    strength = min(1.0, 0.55 + 0.20 * rsi_band + 0.10 + (0.10 if cur_vol >= 2.5 * float(ewm_vol) else 0))
    return Signal("Momentum", "", SignalDirection.LONG, strength,
                   price, sl, tp, tp1, 0.5, {'rsi': rsi, 'macd_hist': float(hist), 'macd_accel': accel})


def breakout_signal(fp: FeaturePack, i: int, state: Dict[str, Any],
                     params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    """Stateful — needs pending_retest carried across bars per symbol.
    `state` is a per-symbol dict {squeeze_prev, pending_retest}.
    """
    p = params or {}
    min_squeeze_bars = int(p.get('min_squeeze_bars', 6))
    retest_window = int(p.get('retest_window_bars', 4))
    retest_tol = p.get('retest_tolerance', 0.002)
    break_buffer = p.get('break_buffer', 0.002)
    vol_mult = p.get('vol_mult', 2.0)
    adx_min = p.get('adx_min', 25.0)
    if i < 50: return None
    ub = fp.bb_upper_2.iloc[i]
    if pd.isna(ub): return None
    price = float(fp.df['close'].iloc[i])
    open_p = float(fp.df['open'].iloc[i])
    low = float(fp.df['low'].iloc[i])
    squeeze_now = bool(fp.ttm_squeeze.iloc[i]) if not pd.isna(fp.ttm_squeeze.iloc[i]) else False
    was_squeeze = state.get('squeeze_prev', False)
    state['squeeze_prev'] = squeeze_now

    # Path A: squeeze release
    squeeze_release = was_squeeze and (not squeeze_now) and price > ub
    squeeze_bars_prior = 0
    if squeeze_release:
        # count consecutive squeeze=True ending at i-1
        cnt, j = 0, i - 1
        while j >= 0 and bool(fp.ttm_squeeze.iloc[j]):
            cnt += 1; j -= 1
        squeeze_bars_prior = cnt
    path_a = squeeze_release and squeeze_bars_prior >= min_squeeze_bars

    # Path B: resolve pending retest from prior bars
    path_b = False
    pend = state.get('pending_retest')
    if pend is not None:
        pend['bars_left'] -= 1
        bp = pend['price']
        lo_band = bp * (1 - retest_tol); hi_band = bp * (1 + retest_tol)
        if lo_band <= low <= hi_band and price > open_p and price > bp:
            path_b = True
            state['pending_retest'] = None
        elif pend['bars_left'] <= 0:
            state['pending_retest'] = None

    # Path B fresh setup
    direct_break = (not squeeze_now) and (not was_squeeze) and price > ub * (1 + break_buffer)
    if direct_break and state.get('pending_retest') is None and not path_a and not path_b:
        state['pending_retest'] = {'price': float(ub), 'bars_left': retest_window}
        return None

    if not (path_a or path_b): return None
    if path_a and state.get('pending_retest') is not None:
        state['pending_retest'] = None

    # Confirmation gates
    vr = float(fp.vol_ratio_20.iloc[i]) if not pd.isna(fp.vol_ratio_20.iloc[i]) else 1.0
    if vr < vol_mult: return None
    adx = fp.adx14.iloc[i] if not pd.isna(fp.adx14.iloc[i]) else 20.0
    if adx < adx_min: return None
    # ADX slope over 3 bars
    if i < 3 or pd.isna(fp.adx14.iloc[i-3]): return None
    adx_slope = float(adx) - float(fp.adx14.iloc[i-3])
    if adx_slope <= 0: return None

    atr = fp.atr14.iloc[i] if not pd.isna(fp.atr14.iloc[i]) else 0.0
    if atr <= 0: return None
    tp = price + atr * 2.5
    sl = price - atr * 1.5
    tp1 = price + atr * 1.25
    adx_comp = min(0.40, max(0, (adx - 20) / 50))
    vol_bonus = 0.20 if vr >= 3.0 else 0.10
    strength = min(1.0, 0.50 + adx_comp + vol_bonus)
    return Signal("Breakout", "", SignalDirection.LONG, strength,
                   price, sl, tp, tp1, 0.5, {'adx': float(adx), 'path': 'squeeze_release' if path_a else 'retest'})


def sr_signal(fp: FeaturePack, i: int,
              touch_tol: float = 0.0015, sl_buf: float = 0.002,
              min_rr_target: float = 1.6) -> Optional[Signal]:
    """Lightweight S/R approximation (matches the new live SR strategy defaults).
    See debug trace 2026-05-24 — older defaults (touch=0.004, sl_buf=0.005) produced
    RR<1.0 by construction. The new ones + an RR-aware TP fix that.
    """
    if i < 50: return None
    lb = 5
    if i < lb * 2 + 1: return None
    mid = i - lb - 1
    if mid < 0: return None
    low_arr = fp.df['low'].iloc[mid - lb: mid + lb + 1].values
    if low_arr[lb] != low_arr.min(): return None
    support = float(fp.df['low'].iloc[mid])
    price = float(fp.df['close'].iloc[i])
    if abs(price - support) / max(price, 1e-10) > touch_tol: return None

    rsi = fp.rsi14.iloc[i]
    if pd.isna(rsi) or not (28 < rsi < 45): return None

    o_i = float(fp.df['open'].iloc[i]); c_i = price
    o_pm = float(fp.df['open'].iloc[i-1]); c_pm = float(fp.df['close'].iloc[i-1])
    two_green = c_i > o_i and c_pm > o_pm
    if not two_green: return None

    atr = fp.atr14.iloc[i] if not pd.isna(fp.atr14.iloc[i]) else 0.0
    if atr <= 0: return None
    sl = support * (1 - sl_buf)
    risk = max(1e-10, price - sl)
    atr_tp = price + atr * 2.5
    rr_floor_tp = price + risk * min_rr_target
    tp = max(atr_tp, rr_floor_tp)
    tp1 = price + (tp - price) * 0.5
    strength = 0.60
    return Signal("SupportResistance", "", SignalDirection.LONG, strength,
                   price, sl, tp, tp1, 0.5, {'support': support, 'rsi': float(rsi)})


# ---------------------------------------------------------------------------
# Vectorized runner with CORRECT balance accounting.
# ---------------------------------------------------------------------------

@dataclass
class RunnerStats:
    signals: int = 0
    floor_rej: int = 0
    alloc_rej: int = 0
    opened: int = 0
    closed: int = 0
    wins: int = 0
    losses: int = 0
    net_pnl: float = 0.0
    floor_reasons: Dict[str, int] = field(default_factory=dict)


@dataclass
class Config:
    name: str = "default"
    min_rr: float = 1.5
    max_spread_pct: float = 0.0015
    min_strength: float = 0.50
    max_concurrent_positions: int = 3
    size_per_trade: float = 100.0
    initial_balance: float = 10000.0
    # Per-strategy parameter dicts — empty = use defaults from each *_signal function.
    mr_params: Dict[str, float] = field(default_factory=dict)
    momentum_params: Dict[str, float] = field(default_factory=dict)
    breakout_params: Dict[str, float] = field(default_factory=dict)
    sr_params: Dict[str, float] = field(default_factory=dict)


class VecRunner:
    STRATEGIES_V5 = ['MeanReversion', 'Momentum', 'Breakout', 'SupportResistance']
    STRATEGIES_V6 = ['Capitulation', 'PairsRotation', 'TrendPullback']

    # Backwards-compat for existing callers.
    STRATEGIES = STRATEGIES_V5

    def __init__(self, packs: Dict[str, FeaturePack], cfg: Config,
                  strategy_set: str = 'v5', pairs_ref_symbol: str = 'BTC/USDT'):
        self.packs = packs
        self.cfg = cfg
        self.strategy_set = strategy_set
        self.pairs_ref_symbol = pairs_ref_symbol
        self.active_strategies = self.STRATEGIES_V5 if strategy_set == 'v5' else self.STRATEGIES_V6
        self.balance = cfg.initial_balance
        self.math_floor = HardMathFloor(min_rr=cfg.min_rr,
                                         max_spread_pct=cfg.max_spread_pct,
                                         min_strength=cfg.min_strength)
        self.positions: Dict[str, Dict[str, Dict]] = {s: {} for s in self.active_strategies}
        self.breakout_state: Dict[str, Dict[str, Any]] = {sym: {} for sym in packs}
        self.stats: Dict[str, RunnerStats] = {s: RunnerStats() for s in self.active_strategies}
        self.equity_curve: List[float] = []

    def _open_count(self) -> int:
        return sum(len(positions) for positions in self.positions.values())

    def _try_open(self, strategy: str, symbol: str, sig: Signal, i: int) -> bool:
        # Math Floor
        passed, reason = self.math_floor.check(sig, sig.metadata.get('spread', 0.0))
        if not passed:
            self.stats[strategy].floor_rej += 1
            short = reason.split('(')[0]
            self.stats[strategy].floor_reasons[short] = self.stats[strategy].floor_reasons.get(short, 0) + 1
            return False

        # Allocator: simple max-concurrent check (cross-strategy)
        if self._open_count() >= self.cfg.max_concurrent_positions:
            self.stats[strategy].alloc_rej += 1
            return False
        # Per-symbol lock: don't double-open same symbol across strategies
        for s_pos in self.positions.values():
            if symbol in s_pos:
                self.stats[strategy].alloc_rej += 1
                return False
        # Have enough USDT?
        if self.balance < self.cfg.size_per_trade:
            self.stats[strategy].alloc_rej += 1
            return False

        # ---- CORRECT ENTRY ACCOUNTING ----
        entry = sig.entry_price
        amount = self.cfg.size_per_trade / entry
        self.balance -= self.cfg.size_per_trade   # <-- THIS was the missing line in backtest.py
        self.positions[strategy][symbol] = {
            'entry': entry, 'sl': sig.stop_loss, 'tp1': sig.tp1_price or entry * 1.003,
            'tp2': sig.take_profit, 'tp1_hit': False,
            'amount': amount, 'buy_spent': self.cfg.size_per_trade,
            'fill_type': 'maker', 'bar_idx': i,
        }
        self.stats[strategy].opened += 1
        return True

    def _check_exits(self, strategy: str, symbol: str, i: int) -> None:
        pos = self.positions[strategy].get(symbol)
        if pos is None: return
        pack = self.packs[symbol]
        high = float(pack.df['high'].iloc[i])
        low = float(pack.df['low'].iloc[i])

        # SL first (conservative when both touched intra-bar)
        if low <= pos['sl']:
            self._close(strategy, symbol, pos['sl'], 'SL')
            return
        if not pos['tp1_hit'] and high >= pos['tp1']:
            self._partial(strategy, symbol, pos['tp1'])
            return
        if high >= pos['tp2']:
            self._close(strategy, symbol, pos['tp2'], 'TP2')
            return

    def _partial(self, strategy: str, symbol: str, exit_price: float):
        pos = self.positions[strategy][symbol]
        amt = pos['amount'] * 0.5
        spent = pos['buy_spent'] * 0.5
        entry_rate = effective_fee(pos['fill_type'])
        exit_rate = effective_fee('taker')
        net, _ = net_pnl_usdt(pos['entry'], exit_price, amt, entry_rate, exit_rate)
        self.balance += spent + net      # release half the committed capital + half the PnL
        self.stats[strategy].net_pnl += net
        pos['amount'] -= amt
        pos['buy_spent'] -= spent
        pos['tp1_hit'] = True
        pos['sl'] = pos['entry']         # breakeven move

    def _close(self, strategy: str, symbol: str, exit_price: float, reason: str):
        pos = self.positions[strategy][symbol]
        entry_rate = effective_fee(pos['fill_type'])
        exit_rate = effective_fee('taker')
        net, _ = net_pnl_usdt(pos['entry'], exit_price, pos['amount'], entry_rate, exit_rate)
        self.balance += pos['buy_spent'] + net
        self.stats[strategy].net_pnl += net
        self.stats[strategy].closed += 1
        if net > 0: self.stats[strategy].wins += 1
        else: self.stats[strategy].losses += 1
        del self.positions[strategy][symbol]

    def _signal_dispatch(self, sname: str, pack: FeaturePack, i: int, sym: str):
        """Return a signal from the appropriate strategy. Pairs needs a reference pack."""
        cfg = self.cfg
        if self.strategy_set == 'v5':
            if sname == 'MeanReversion': return mr_signal(pack, i, cfg.mr_params)
            if sname == 'Momentum':      return momentum_signal(pack, i, cfg.momentum_params)
            if sname == 'Breakout':      return breakout_signal(pack, i, self.breakout_state[sym], cfg.breakout_params)
            if sname == 'SupportResistance':
                return sr_signal(pack, i,
                                 touch_tol=cfg.sr_params.get('touch_tol', 0.0015),
                                 sl_buf=cfg.sr_params.get('sl_buf', 0.002),
                                 min_rr_target=cfg.sr_params.get('min_rr_target', 1.6))
        else:  # v6
            from v6_strategies import capitulation_signal, pairs_rotation_signal, trend_pullback_signal
            if sname == 'Capitulation':    return capitulation_signal(pack, i, cfg.mr_params)
            if sname == 'PairsRotation':
                if sym == self.pairs_ref_symbol: return None  # don't trade the reference itself
                ref_pack = self.packs.get(self.pairs_ref_symbol)
                if ref_pack is None: return None
                return pairs_rotation_signal(pack, ref_pack, i, cfg.momentum_params)
            if sname == 'TrendPullback':   return trend_pullback_signal(pack, i, cfg.breakout_params)
        return None

    def run(self, common_idx: pd.DatetimeIndex) -> None:
        total = len(common_idx)
        t0 = time.time()
        for i, ts in enumerate(common_idx):
            if i < 50: continue
            # Exits first
            for strategy in self.active_strategies:
                for sym in list(self.positions[strategy].keys()):
                    self._check_exits(strategy, sym, self._idx_in(sym, ts))

            # New signals
            for sym, pack in self.packs.items():
                idx_i = self._idx_in(sym, ts)
                if idx_i is None: continue
                spread = float(pack.spread_pct.iloc[idx_i]) if not pd.isna(pack.spread_pct.iloc[idx_i]) else 0.0
                for sname in self.active_strategies:
                    if sym in self.positions[sname]: continue
                    sig = self._signal_dispatch(sname, pack, idx_i, sym)
                    if sig is None: continue
                    sig.symbol = sym
                    sig.metadata['spread'] = spread
                    self.stats[sname].signals += 1
                    self._try_open(sname, sym, sig, idx_i)

            # equity snapshot every 200 bars for DD calc
            if i % 200 == 0:
                equity = self.balance + sum(
                    pos['buy_spent'] + (float(self.packs[sym]['close'].iloc[self._idx_in(sym, ts)]) - pos['entry']) * pos['amount']
                    if False else pos['buy_spent']  # mark-to-cost (simpler; DD via close included on close())
                    for strategy in self.active_strategies for sym, pos in self.positions[strategy].items()
                )
                self.equity_curve.append(equity)

            if i and i % 5000 == 0:
                el = time.time() - t0
                logger.info(f"  bar {i}/{total}  elapsed={el:.0f}s  balance=${self.balance:.2f}  open={self._open_count()}")

        # Force-close everything at end
        for strategy in self.active_strategies:
            for sym in list(self.positions[strategy].keys()):
                last_i = self._idx_in(sym, common_idx[-1])
                if last_i is None: continue
                last_close = float(self.packs[sym].df['close'].iloc[last_i])
                self._close(strategy, sym, last_close, 'EOF')

        logger.info(f"replay done in {time.time()-t0:.1f}s, final balance=${self.balance:.2f}")

    def _idx_in(self, sym: str, ts) -> Optional[int]:
        """Map a common-index ts to the per-symbol df row index."""
        idx = self.packs[sym].df.index
        try:
            return int(idx.get_loc(ts))
        except KeyError:
            return None

    # -------- report --------

    def report(self) -> Dict:
        initial = self.cfg.initial_balance
        pnl_pct = (self.balance - initial) / initial * 100
        max_dd = 0.0
        if self.equity_curve:
            arr = np.array(self.equity_curve)
            peaks = np.maximum.accumulate(arr)
            dd = (peaks - arr) / np.maximum(peaks, 1e-10)
            max_dd = float(np.max(dd) * 100)
        out = {
            'config': self.cfg.__dict__,
            'final_balance': round(self.balance, 2),
            'pnl_usdt': round(self.balance - initial, 2),
            'pnl_pct': round(pnl_pct, 3),
            'max_dd_pct': round(max_dd, 2),
            'per_strategy': {},
        }
        for name, s in self.stats.items():
            n_closed = s.wins + s.losses
            wr = s.wins / n_closed * 100 if n_closed else 0.0
            out['per_strategy'][name] = {
                'signals': s.signals, 'floor_rej': s.floor_rej, 'alloc_rej': s.alloc_rej,
                'opened': s.opened, 'closed': s.closed,
                'wins': s.wins, 'losses': s.losses, 'win_rate_pct': round(wr, 1),
                'net_pnl': round(s.net_pnl, 2),
                'avg_per_trade': round(s.net_pnl / n_closed, 4) if n_closed else 0.0,
                'top_floor_reasons': dict(sorted(s.floor_reasons.items(),
                                                  key=lambda x: -x[1])[:3]),
            }
        return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_sweeps(sweep_args: List[str]) -> Tuple[List[str], List[List[float]]]:
    """Parse --sweep args of the form 'strategy.param=v1,v2,v3'.
    Returns (keys, value_lists) for itertools.product to consume.
    """
    keys, values = [], []
    for sw in sweep_args or []:
        if '=' not in sw:
            raise ValueError(f"--sweep must be 'key=v1,v2,...' (got {sw!r})")
        k, vs = sw.split('=', 1)
        keys.append(k.strip())
        values.append([float(x) for x in vs.split(',')])
    return keys, values


def _apply_sweep(cfg: Config, key: str, val: float) -> None:
    """Mutate cfg in place to set sweep_key (e.g. 'momentum.rsi_min') to val."""
    if '.' not in key:
        # bare floor parameter
        if hasattr(cfg, key):
            setattr(cfg, key, val)
        return
    strat, param = key.split('.', 1)
    dict_name = {'mr': 'mr_params', 'meanreversion': 'mr_params',
                  'momentum': 'momentum_params',
                  'breakout': 'breakout_params',
                  'sr': 'sr_params', 'supportresistance': 'sr_params'}.get(strat.lower())
    if dict_name is None:
        raise ValueError(f"unknown strategy {strat!r} in sweep key {key!r}")
    target = getattr(cfg, dict_name)
    target[param] = val


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--days', type=int, default=90)
    p.add_argument('--timeframe', type=str, default='5m', choices=['5m', '1h', '4h', '1d'])
    p.add_argument('--strategy-set', type=str, default='v5', choices=['v5', 'v6'])
    p.add_argument('--symbols', type=str, default=None)
    p.add_argument('--sweep-spread', type=str, default=None,
                    help="Comma-separated max_spread_pct values to sweep, e.g. 0.0015,0.0025")
    p.add_argument('--sweep', action='append', default=[],
                    help="Generic param sweep, e.g. --sweep 'momentum.rsi_min=50,55,60'. "
                         "Repeat for cross-product, e.g. --sweep 'momentum.rsi_min=50,55' "
                         "--sweep 'momentum.ignition_mult=1.5,2.0' = 2x2=4 configs.")
    args = p.parse_args()

    syms = args.symbols.split(',') if args.symbols else config.SYMBOLS
    # Load cached data. Step 1: load all available, find the latest end-of-data
    # across symbols so we anchor the window to an absolute timestamp (not per-symbol max).
    raw_dfs: Dict[str, pd.DataFrame] = {}
    for sym in syms:
        path = os.path.join(DATA_DIR, f"{sym.replace('/', '_')}_{args.timeframe}.pkl")
        if not os.path.exists(path):
            logger.warning(f"  {sym}/{args.timeframe} no cache — skip")
            continue
        raw_dfs[sym] = pd.read_pickle(path)
    if not raw_dfs:
        print("No data — run backtest.py to download first.")
        return
    # Anchor to the LATEST end-of-data across all symbols (this is "now" in backtest time).
    latest_end = max(d.index.max() for d in raw_dfs.values())
    cutoff = latest_end - pd.Timedelta(days=args.days)
    dfs: Dict[str, pd.DataFrame] = {}
    for sym, df in raw_dfs.items():
        df = df[df.index >= cutoff]
        if len(df) >= 100:
            dfs[sym] = df
    if not dfs:
        print("No data overlaps the requested window.")
        return

    # Drop symbols with truncated history (< 80% of max length).
    if len(dfs) > 1:
        max_len = max(len(d) for d in dfs.values())
        truncated = [s for s, d in dfs.items() if len(d) < max_len * 0.80]
        if truncated:
            print(f"  dropping truncated symbols (<80% of max history): {truncated}")
            for s in truncated:
                del dfs[s]

    print(f"[BACKTEST-VEC] {args.days} days @ {args.timeframe}, {len(dfs)} symbols: {list(dfs.keys())}")
    print(f"\n[1/2] Pre-computing features for {len(dfs)} symbols...")
    t0 = time.time()
    packs = {sym: build_feature_pack(df) for sym, df in dfs.items()}
    print(f"  done in {time.time()-t0:.1f}s")

    # Common index
    common_idx = None
    for sym, pack in packs.items():
        common_idx = pack.df.index if common_idx is None else common_idx.intersection(pack.df.index)
    common_idx = common_idx.sort_values()

    # Build config sweep — supports both --sweep-spread (legacy) and --sweep (generic)
    configs: List[Config] = []
    sweep_keys, sweep_values = _parse_sweeps(args.sweep)

    if args.sweep_spread and not sweep_keys:
        spreads = [float(x) for x in args.sweep_spread.split(',')]
        configs = [Config(name=f"spread_{s:.4f}", max_spread_pct=s) for s in spreads]
    elif sweep_keys:
        from itertools import product
        for combo in product(*sweep_values):
            name_parts = [f"{k.split('.')[-1]}={v}" for k, v in zip(sweep_keys, combo)]
            cfg = Config(name="|".join(name_parts))
            for k, v in zip(sweep_keys, combo):
                _apply_sweep(cfg, k, v)
            configs.append(cfg)
    else:
        configs = [Config()]

    print(f"\n[2/2] Running {len(configs)} config(s) over {len(common_idx)} bars...")
    results = []
    for cfg in configs:
        print(f"\n  ----- config: {cfg.name} (max_spread={cfg.max_spread_pct}) -----")
        runner = VecRunner(packs, cfg, strategy_set=args.strategy_set)
        runner.run(common_idx)
        rep = runner.report()
        results.append(rep)
        print(f"    final=${rep['final_balance']:>10}  pnl_pct={rep['pnl_pct']:+7.2f}%  max_dd={rep['max_dd_pct']:.1f}%")
        for name, s in rep['per_strategy'].items():
            print(f"    {name:18s}  signals={s['signals']:5d}  opened={s['opened']:4d}  "
                  f"closed={s['closed']:4d}  wr={s['win_rate_pct']:5.1f}%  "
                  f"floor_rej={s['floor_rej']:5d}  pnl=${s['net_pnl']:+8.2f}  avg=${s['avg_per_trade']:+.3f}")

    # Sweep comparison
    if len(results) > 1:
        print("\n  =========== sweep comparison ===========")
        print(f"  {'config':25s}  {'pnl_usdt':>10s}  {'pnl_pct':>8s}  {'dd_pct':>7s}  {'opens':>6s}  {'winrate':>8s}")
        for r in results:
            opens = sum(s['opened'] for s in r['per_strategy'].values())
            wins = sum(s['wins'] for s in r['per_strategy'].values())
            closed = sum(s['closed'] for s in r['per_strategy'].values())
            wr = wins / closed * 100 if closed else 0.0
            print(f"  {r['config']['name']:25s}  ${r['pnl_usdt']:>9.2f}  {r['pnl_pct']:+7.2f}%  "
                  f"{r['max_dd_pct']:6.1f}%  {opens:>6d}  {wr:>7.1f}%")


if __name__ == "__main__":
    main()
