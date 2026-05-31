"""backtest_perps.py — perpetual-futures equivalent backtest.

PURELY RESEARCH. Tests "what if perps were available?" — Binance perps are
restricted under German MiFID II / MiCAR rules for retail, so this is NOT
intended to be deployed; it's a theoretical ceiling test for V5/V6 strategies
when short selling and leverage are allowed.

Differences from spot:
  * Fees: 0.02% maker / 0.04% taker (vs 0.08% / 0.10% spot) — 5× lower
  * Leverage: configurable, default 3× — multiplies both PnL and risk
  * Shorts: any LONG strategy gets a mirrored SHORT entry condition
  * Funding cost: ignored (typical 4h-funding average is ~5bps/day, dwarfed by
    the per-trade move on daily bars; would matter for very long holds)

Particularly relevant for PairsRotation: the V6 backtest already showed real
edge on the long side. On perps you can do the MATCHING SHORT on the
outperformer, making it a true delta-neutral pair trade.
"""
from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

os.environ.setdefault('BINANCE_TEST_API_KEY', '')
os.environ.setdefault('BINANCE_TEST_SECRET', '')
import config
config.FORCE_PAPER = True
config.ENABLE_TELEGRAM = False

logging.basicConfig(level=logging.WARNING, format='%(message)s')
logger = logging.getLogger("backtest_perps")
logger.setLevel(logging.INFO)
for n in ['V4Strategy.Breakout', 'V4Strategy.Momentum', 'V4Strategy.MR',
           'V4Strategy.SR', 'V4Broker', 'V4Risk', 'V4AI', 'V4OHLCVCache']:
    logging.getLogger(n).setLevel(logging.ERROR)

from strategy_base import Signal, SignalDirection
from backtest_vectorized import build_feature_pack, FeaturePack, mr_signal, momentum_signal, breakout_signal, sr_signal
from v6_strategies import capitulation_signal, pairs_rotation_signal, trend_pullback_signal

DATA_DIR = "backtest_data"

# Binance perpetual futures fee schedule (USDT-margined)
PERP_MAKER_FEE = 0.0002    # 0.02%
PERP_TAKER_FEE = 0.0004    # 0.04%


# ---------------------------------------------------------------------------
# Short mirror functions — flip each long strategy's entry direction.
# ---------------------------------------------------------------------------

def mr_short_signal(fp: FeaturePack, i: int, params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    """Mirror of mean reversion: short when extremely overbought + bearish reversion signal.

    Triggers:
      * RSI(14) > 68 (vs <32 for long)
      * Price >= BB upper (vs <= BB lower)
      * StochRSI K > 80 (vs <20)
      * Price > VWAP + 0.8 ATR (vs below)
      * Strong-uptrend filter inverted: refuse to short into ADX > 30 + EMA up-aligned
    """
    p = params or {}
    if i < 50: return None
    rsi = fp.rsi14.iloc[i]
    if pd.isna(rsi) or rsi <= 68: return None
    adx = fp.adx14.iloc[i] if not pd.isna(fp.adx14.iloc[i]) else 20.0
    ema_align = 1 if (fp.ema9.iloc[i] > fp.ema21.iloc[i] and fp.ema21.iloc[i] > fp.ema21.iloc[i-1]) else \
                -1 if (fp.ema9.iloc[i] < fp.ema21.iloc[i] and fp.ema21.iloc[i] < fp.ema21.iloc[i-1]) else 0
    if adx > 30 and ema_align == 1: return None  # don't short into a strong uptrend
    price = float(fp.df['close'].iloc[i])
    if price <= fp.bb_upper_18.iloc[i]: return None
    if pd.isna(fp.stoch_k.iloc[i]) or fp.stoch_k.iloc[i] < 80: return None
    atr = fp.atr14.iloc[i] if not pd.isna(fp.atr14.iloc[i]) else 0.0
    if atr <= 0: return None
    vwap_dist = (price - fp.vwap_50.iloc[i]) / (atr + 1e-10)  # POSITIVE means above VWAP
    if vwap_dist < 0.8: return None
    # Short: TP below entry, SL above entry
    tp = price - atr * 2.5
    sl = price + atr * 1.5
    tp1 = price * 0.997
    strength = min(1.0, 0.55 + 0.20 * max(0, (rsi - 68) / 32))
    return Signal("MeanReversion_S", "", SignalDirection.SHORT, strength,
                   price, sl, tp, tp1, 0.5, {'rsi': rsi, 'vwap_dist': float(vwap_dist)})


def momentum_short_signal(fp: FeaturePack, i: int, params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    """Mirror momentum: short when in downtrend with accelerating downward MACD + volume ignition."""
    p = params or {}
    if i < 50: return None
    rsi = fp.rsi14.iloc[i]
    if pd.isna(rsi) or not (28 < rsi < 45): return None  # mid-bearish, not capitulation
    ef = fp.ema9.iloc[i]; es = fp.ema21.iloc[i]; es_prev = fp.ema21.iloc[i-1]
    if not (ef < es and es < es_prev): return None  # downtrend
    hist = fp.macd_hist.iloc[i]
    if pd.isna(hist) or hist >= 0: return None
    if i < 3 or pd.isna(fp.macd_hist.iloc[i-1]) or pd.isna(fp.macd_hist.iloc[i-2]): return None
    accel = float(hist) - 2 * float(fp.macd_hist.iloc[i-1]) + float(fp.macd_hist.iloc[i-2])
    if accel >= 0: return None  # histogram still accelerating DOWN (more negative)
    cur_vol = float(fp.df['volume'].iloc[i])
    ewm_vol = fp.vol_ewm10.iloc[i]
    if pd.isna(ewm_vol) or cur_vol < 1.8 * float(ewm_vol): return None
    if pd.isna(fp.vol_ratio_20.iloc[i]) or fp.vol_ratio_20.iloc[i] < 1.3: return None
    price = float(fp.df['close'].iloc[i])
    atr = fp.atr14.iloc[i] if not pd.isna(fp.atr14.iloc[i]) else 0.0
    if atr <= 0: return None
    tp = price - atr * 3.0
    sl = min(price + atr * 1.5, es * 1.005)
    tp1 = price - atr * 1.5
    rsi_band = (45 - rsi) / 17.0
    strength = min(1.0, 0.55 + 0.20 * rsi_band + 0.10)
    return Signal("Momentum_S", "", SignalDirection.SHORT, strength,
                   price, sl, tp, tp1, 0.5, {'rsi': rsi, 'macd_accel': accel})


def pairs_rotation_short_signal(fp: FeaturePack, ref_fp: FeaturePack, i: int,
                                 params: Optional[Dict[str, float]] = None) -> Optional[Signal]:
    """Mirror PairsRotation: short the OUTPERFORMER when ratio is >sigma above mean.
    Combined with the long-side signal on the underperformer pair, this becomes
    a delta-neutral pair trade.
    """
    p = params or {}
    lookback = int(p.get('lookback_bars', 180))
    sigma_threshold = p.get('sigma', 2.0)
    sl_atr_mult = p.get('sl_atr_mult', 2.5)
    tp_atr_mult = p.get('tp_atr_mult', 5.0)
    min_rr = p.get('min_rr', 2.0)

    if i < lookback: return None
    ref_idx_target = fp.df.index[i]
    try:
        ref_i = int(ref_fp.df.index.get_loc(ref_idx_target))
    except KeyError:
        return None
    if ref_i < lookback: return None
    asset_close = fp.df['close'].iloc[i - lookback: i + 1].values
    ref_close = ref_fp.df['close'].iloc[ref_i - lookback: ref_i + 1].values
    if len(asset_close) != len(ref_close) or len(asset_close) < lookback // 2: return None
    if (asset_close <= 0).any() or (ref_close <= 0).any(): return None
    ratio = np.log(asset_close / ref_close)
    mean = float(ratio.mean()); std = float(ratio.std())
    if std <= 0: return None
    cur_z = (float(ratio[-1]) - mean) / std
    # Short when ratio is >sigma ABOVE mean (outperformer is overextended)
    if cur_z <= sigma_threshold: return None

    price = float(fp.df['close'].iloc[i])
    atr = fp.atr14.iloc[i]
    if pd.isna(atr) or atr <= 0: return None
    entry = price
    sl = entry + sl_atr_mult * float(atr)
    tp = entry - tp_atr_mult * float(atr)
    tp1 = entry - (entry - tp) * 0.5
    if sl <= entry: return None
    rr = (entry - tp) / (sl - entry)
    if rr < min_rr: return None
    z_overshoot = cur_z - sigma_threshold
    strength = min(1.0, 0.60 + 0.10 * min(1.0, z_overshoot / 2.0))
    return Signal("PairsRotation_S", "", SignalDirection.SHORT, strength,
                   entry, sl, tp, tp1, 0.5,
                   {'z_score': float(cur_z), 'ratio_mean': mean, 'ratio_std': std})


# ---------------------------------------------------------------------------
# Perp runner — handles longs AND shorts with leverage + perp fees.
# ---------------------------------------------------------------------------

@dataclass
class PerpStats:
    signals_long: int = 0; signals_short: int = 0
    opened_long: int = 0; opened_short: int = 0
    wins_long: int = 0; wins_short: int = 0
    losses_long: int = 0; losses_short: int = 0
    net_pnl: float = 0.0
    floor_rej: int = 0; alloc_rej: int = 0


@dataclass
class PerpConfig:
    name: str = "perp_default"
    leverage: float = 3.0
    size_per_trade_usdt: float = 100.0   # notional
    max_concurrent: int = 5              # higher with leverage (need to manage exposure)
    initial_balance: float = 10000.0
    use_perp_fees: bool = True
    enable_shorts: bool = True
    enable_longs: bool = True
    # Strategies: dict of {name: 'long'|'short'|'both'}
    enabled_strategies: Dict[str, str] = field(default_factory=lambda: {
        'PairsRotation': 'both',
        'MeanReversion': 'both',
        'Momentum': 'both',
        'TrendPullback': 'long',  # no clean short mirror written
    })


def perp_net_pnl(direction: str, entry: float, exit_: float, notional: float,
                  leverage: float, entry_fee_rate: float, exit_fee_rate: float) -> float:
    """PnL on a perp position. Notional = position notional ($100 default).
    Effective position size = notional * leverage. Fees paid on each side.
    """
    if direction == 'long':
        gross_pct = (exit_ - entry) / entry
    else:
        gross_pct = (entry - exit_) / entry  # short PnL is inverted
    levered_gross = notional * leverage * gross_pct
    # Fees on both sides — paid on notional*leverage (the effective position size)
    fees = notional * leverage * (entry_fee_rate + exit_fee_rate)
    return levered_gross - fees


class PerpRunner:
    """Pared-down runner adapted for perp economics + short signals."""

    def __init__(self, packs: Dict[str, FeaturePack], cfg: PerpConfig,
                  pairs_ref_symbol: str = 'BTC/USDT'):
        self.packs = packs
        self.cfg = cfg
        self.pairs_ref_symbol = pairs_ref_symbol
        self.balance = cfg.initial_balance
        # positions[strategy][symbol] = dict (entry, sl, tp, direction, notional, etc.)
        self.positions: Dict[str, Dict[str, Dict]] = {n: {} for n in cfg.enabled_strategies}
        self.stats: Dict[str, PerpStats] = {n: PerpStats() for n in cfg.enabled_strategies}
        self.breakout_state: Dict[str, Dict[str, Any]] = {sym: {} for sym in packs}
        self.equity_curve: List[float] = []

    def _open_count(self) -> int:
        return sum(len(p) for p in self.positions.values())

    def _signal_dispatch(self, sname: str, side: str, pack: FeaturePack, i: int, sym: str) -> Optional[Signal]:
        if sname == 'PairsRotation':
            if sym == self.pairs_ref_symbol: return None
            ref = self.packs.get(self.pairs_ref_symbol)
            if ref is None: return None
            if side == 'long':  return pairs_rotation_signal(pack, ref, i)
            if side == 'short': return pairs_rotation_short_signal(pack, ref, i)
        if sname == 'MeanReversion':
            if side == 'long':  return mr_signal(pack, i)
            if side == 'short': return mr_short_signal(pack, i)
        if sname == 'Momentum':
            if side == 'long':  return momentum_signal(pack, i)
            if side == 'short': return momentum_short_signal(pack, i)
        if sname == 'TrendPullback':
            if side == 'long':  return trend_pullback_signal(pack, i)
        return None

    def _try_open(self, sname: str, sym: str, sig: Signal, direction: str, i: int) -> bool:
        if self._open_count() >= self.cfg.max_concurrent:
            self.stats[sname].alloc_rej += 1
            return False
        # don't double-open same symbol+direction across strategies (allow long+short on same sym)
        for s_pos in self.positions.values():
            existing = s_pos.get(sym)
            if existing is not None and existing.get('direction') == direction:
                self.stats[sname].alloc_rej += 1
                return False
        if self.balance < self.cfg.size_per_trade_usdt:
            self.stats[sname].alloc_rej += 1
            return False

        # Margin deducted from balance is notional (1x cash equivalent) — leverage borrows the rest.
        self.balance -= self.cfg.size_per_trade_usdt
        self.positions[sname][sym] = {
            'entry': sig.entry_price, 'sl': sig.stop_loss, 'tp': sig.take_profit,
            'tp1': sig.tp1_price or sig.entry_price, 'tp1_hit': False,
            'direction': direction, 'notional': self.cfg.size_per_trade_usdt,
            'leverage': self.cfg.leverage, 'bar_idx': i,
        }
        if direction == 'long': self.stats[sname].opened_long += 1
        else: self.stats[sname].opened_short += 1
        return True

    def _check_exits(self, sname: str, sym: str, i: int):
        pos = self.positions[sname].get(sym)
        if pos is None: return
        pack = self.packs[sym]
        high = float(pack.df['high'].iloc[i])
        low = float(pack.df['low'].iloc[i])

        direction = pos['direction']
        if direction == 'long':
            # For long: SL triggers if low <= sl (price dropped); TP if high >= tp
            if low <= pos['sl']:
                self._close(sname, sym, pos['sl'], 'SL'); return
            if not pos['tp1_hit'] and high >= pos['tp1']:
                self._partial(sname, sym, pos['tp1']); return
            if high >= pos['tp']:
                self._close(sname, sym, pos['tp'], 'TP2'); return
        else:  # short
            # For short: SL triggers if high >= sl (price rose); TP if low <= tp
            if high >= pos['sl']:
                self._close(sname, sym, pos['sl'], 'SL'); return
            if not pos['tp1_hit'] and low <= pos['tp1']:
                self._partial(sname, sym, pos['tp1']); return
            if low <= pos['tp']:
                self._close(sname, sym, pos['tp'], 'TP2'); return

    def _partial(self, sname: str, sym: str, exit_price: float):
        pos = self.positions[sname][sym]
        half_notional = pos['notional'] * 0.5
        entry_rate = PERP_MAKER_FEE
        exit_rate = PERP_TAKER_FEE
        pnl = perp_net_pnl(pos['direction'], pos['entry'], exit_price,
                            half_notional, pos['leverage'], entry_rate, exit_rate)
        self.balance += half_notional + pnl
        self.stats[sname].net_pnl += pnl
        if pnl > 0:
            if pos['direction'] == 'long': self.stats[sname].wins_long += 1
            else: self.stats[sname].wins_short += 1
        else:
            if pos['direction'] == 'long': self.stats[sname].losses_long += 1
            else: self.stats[sname].losses_short += 1
        pos['notional'] -= half_notional
        pos['tp1_hit'] = True
        pos['sl'] = pos['entry']  # breakeven move

    def _close(self, sname: str, sym: str, exit_price: float, reason: str):
        pos = self.positions[sname][sym]
        entry_rate = PERP_MAKER_FEE
        exit_rate = PERP_TAKER_FEE
        pnl = perp_net_pnl(pos['direction'], pos['entry'], exit_price,
                            pos['notional'], pos['leverage'], entry_rate, exit_rate)
        self.balance += pos['notional'] + pnl
        self.stats[sname].net_pnl += pnl
        if pnl > 0:
            if pos['direction'] == 'long': self.stats[sname].wins_long += 1
            else: self.stats[sname].wins_short += 1
        else:
            if pos['direction'] == 'long': self.stats[sname].losses_long += 1
            else: self.stats[sname].losses_short += 1
        del self.positions[sname][sym]

    def _idx_in(self, sym: str, ts) -> Optional[int]:
        try: return int(self.packs[sym].df.index.get_loc(ts))
        except KeyError: return None

    def run(self, common_idx: pd.DatetimeIndex):
        for k, ts in enumerate(common_idx):
            if k < 50: continue
            # Exits first
            for sname in list(self.positions.keys()):
                for sym in list(self.positions[sname].keys()):
                    i = self._idx_in(sym, ts)
                    if i is None: continue
                    self._check_exits(sname, sym, i)
            # New signals
            for sname, side_mode in self.cfg.enabled_strategies.items():
                sides = []
                if self.cfg.enable_longs  and side_mode in ('long', 'both'):  sides.append('long')
                if self.cfg.enable_shorts and side_mode in ('short', 'both'): sides.append('short')
                for sym, pack in self.packs.items():
                    i = self._idx_in(sym, ts)
                    if i is None: continue
                    if sym in self.positions[sname]: continue
                    for side in sides:
                        sig = self._signal_dispatch(sname, side, pack, i, sym)
                        if sig is None: continue
                        if side == 'long': self.stats[sname].signals_long += 1
                        else: self.stats[sname].signals_short += 1
                        self._try_open(sname, sym, sig, side, i)
                        break  # one signal per symbol per bar

        # Force-close at end
        last_ts = common_idx[-1]
        for sname in list(self.positions.keys()):
            for sym in list(self.positions[sname].keys()):
                i = self._idx_in(sym, last_ts)
                if i is None: continue
                last_close = float(self.packs[sym].df['close'].iloc[i])
                self._close(sname, sym, last_close, 'EOF')

    def report(self) -> Dict:
        pnl_pct = (self.balance - self.cfg.initial_balance) / self.cfg.initial_balance * 100
        out = {
            'final_balance': round(self.balance, 2),
            'pnl_pct': round(pnl_pct, 3),
            'config': {'leverage': self.cfg.leverage, 'fees': 'perp',
                        'enable_shorts': self.cfg.enable_shorts,
                        'enable_longs': self.cfg.enable_longs},
            'per_strategy': {},
        }
        for name, s in self.stats.items():
            wins = s.wins_long + s.wins_short
            losses = s.losses_long + s.losses_short
            wr = wins / (wins + losses) * 100 if (wins + losses) else 0.0
            out['per_strategy'][name] = {
                'signals_long': s.signals_long, 'signals_short': s.signals_short,
                'opened_long': s.opened_long, 'opened_short': s.opened_short,
                'wins': wins, 'losses': losses, 'win_rate_pct': round(wr, 1),
                'net_pnl': round(s.net_pnl, 2),
            }
        return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--days', type=int, default=1095)
    p.add_argument('--timeframe', type=str, default='1d', choices=['5m', '1h', '4h', '1d'])
    p.add_argument('--leverage', type=float, default=3.0)
    p.add_argument('--longs-only', action='store_true')
    p.add_argument('--shorts-only', action='store_true')
    args = p.parse_args()

    syms = config.SYMBOLS
    raw_dfs: Dict[str, pd.DataFrame] = {}
    for sym in syms:
        path = os.path.join(DATA_DIR, f"{sym.replace('/', '_')}_{args.timeframe}.pkl")
        if not os.path.exists(path): continue
        raw_dfs[sym] = pd.read_pickle(path)
    if not raw_dfs:
        print("No data."); return
    latest_end = max(d.index.max() for d in raw_dfs.values())
    cutoff = latest_end - pd.Timedelta(days=args.days)
    dfs = {s: d[d.index >= cutoff] for s, d in raw_dfs.items()}
    dfs = {s: d for s, d in dfs.items() if len(d) >= 100}
    if not dfs:
        print("No data overlaps window."); return
    max_len = max(len(d) for d in dfs.values())
    dfs = {s: d for s, d in dfs.items() if len(d) >= max_len * 0.80}

    print(f"[PERPS BACKTEST] {args.days}d @ {args.timeframe}, {len(dfs)} symbols, leverage={args.leverage}x")
    print("  Pre-computing features...")
    t0 = time.time()
    packs = {sym: build_feature_pack(df) for sym, df in dfs.items()}
    print(f"  done in {time.time()-t0:.1f}s")
    common_idx = None
    for p_ in packs.values():
        common_idx = p_.df.index if common_idx is None else common_idx.intersection(p_.df.index)
    common_idx = common_idx.sort_values()

    cfg = PerpConfig(name='perp', leverage=args.leverage,
                      enable_shorts=not args.longs_only, enable_longs=not args.shorts_only)
    runner = PerpRunner(packs, cfg)
    print(f"\n  Running over {len(common_idx)} bars...")
    runner.run(common_idx)
    rep = runner.report()
    print(f"\n  final_balance: ${rep['final_balance']}  pnl={rep['pnl_pct']:+.2f}%")
    for name, s in rep['per_strategy'].items():
        print(f"    {name:18s}  opens_L={s['opened_long']:4d} opens_S={s['opened_short']:4d}  "
              f"wr={s['win_rate_pct']:5.1f}%  pnl=${s['net_pnl']:+8.2f}")


if __name__ == "__main__":
    main()
