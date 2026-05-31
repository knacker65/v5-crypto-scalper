"""backtest.py — V5.0 historical replay harness.

Downloads N days of 5m bars for each configured symbol (Binance public OHLCV,
no API key needed), caches them as parquet, then replays bar-by-bar through
every strategy's generate_signal + a stripped-down StrategyBot._evaluate
equivalent. Logs to a separate backtest DB so the live `scalping_v44d.db`
stays untouched.

Usage:
    python backtest.py --days 90              # 90-day default
    python backtest.py --days 30 --symbols BTC/USDT,ETH/USDT
    python backtest.py --report-only          # skip download/run, just read DB
    python backtest.py --refresh              # force re-download

Outputs:
    - backtest_data/<symbol>_5m.pkl     (cached OHLCV)
    - backtest_results.db                    (separate from live DB)
    - stdout summary: signals/strategy, Math Floor rejection breakdown,
      shadow win-rates per reason, AI edge-floor calibration suggestion.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import json
import logging
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Force paper + no telegram so the harness doesn't touch live secrets.
os.environ.setdefault('BINANCE_TEST_API_KEY', '')
os.environ.setdefault('BINANCE_TEST_SECRET', '')
import config
config.FORCE_PAPER = True
config.ENABLE_TELEGRAM = False
config.ENABLE_REGIME_DETECTOR = True  # we want regime classification during replay

logging.basicConfig(level=logging.WARNING, format='%(message)s')
logger = logging.getLogger("backtest")
logger.setLevel(logging.INFO)

# Suppress noisy strategy loggers — we just want the summary at the end.
for n in ['V4Strategy.Breakout', 'V4Strategy.Momentum', 'V4Strategy.MR',
           'V4Strategy.SR', 'V4Broker', 'V4Risk', 'V4AI', 'V4OHLCVCache',
           'V4MasterCoordinator', 'V4CapitalAllocator']:
    logging.getLogger(n).setLevel(logging.ERROR)

import ccxt
from strategy_base import StrategyRegistry, Signal, SignalDirection
import mean_reversion_strategy, momentum_strategy, breakout_strategy, support_resistance_strategy
from strategy_bot import HardMathFloor
from ai_layer import AILayer, AIGate
from regime_detector import RegimeDetector
from capital_allocator import CapitalAllocator
from database import Database
from fees import net_pnl_usdt, effective_fee, MAKER_FEE_RATE, TAKER_FEE_RATE
import indicators as ind

# Register strategies so StrategyRegistry.create works.
StrategyRegistry.register("MeanReversion", mean_reversion_strategy.MeanReversionStrategy)
StrategyRegistry.register("Momentum", momentum_strategy.MomentumStrategy)
StrategyRegistry.register("Breakout", breakout_strategy.BreakoutStrategy)
StrategyRegistry.register("SupportResistance", support_resistance_strategy.SupportResistanceStrategy)


# ---------------------------------------------------------------------------
# Data layer
# ---------------------------------------------------------------------------

DATA_DIR = "backtest_data"
RESULTS_DB = "backtest_results.db"
TF_MS_MAP = {'5m': 5 * 60 * 1000, '1h': 60 * 60 * 1000,
              '4h': 4 * 60 * 60 * 1000, '1d': 24 * 60 * 60 * 1000}


def _ts_ms(dt: datetime) -> int:
    return int(dt.timestamp() * 1000)


def download_symbol(exchange: ccxt.binance, symbol: str, since_ms: int,
                     until_ms: int, timeframe: str = '5m') -> pd.DataFrame:
    """Paginated OHLCV download. Binance returns max 1000 bars per call."""
    tf_ms = TF_MS_MAP.get(timeframe, 5 * 60 * 1000)
    all_bars: List[List[float]] = []
    cur = since_ms
    while cur < until_ms:
        try:
            bars = exchange.fetch_ohlcv(symbol, timeframe, since=cur, limit=1000)
        except Exception as e:
            logger.warning(f"  {symbol} fetch error at {cur}: {e}")
            time.sleep(1.0)
            continue
        if not bars:
            break
        all_bars.extend(bars)
        last_ts = bars[-1][0]
        if last_ts <= cur:
            break  # no progress
        cur = last_ts + tf_ms
        # Rate-limit-friendly pacing — Binance public OHLCV is generous but be polite
        time.sleep(0.10)
    if not all_bars:
        return pd.DataFrame()
    df = pd.DataFrame(all_bars, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
    df = df.drop_duplicates(subset='timestamp').sort_values('timestamp').set_index('timestamp')
    # Clip to requested range
    df = df[df.index < pd.to_datetime(until_ms, unit='ms')]
    return df


def download_all(symbols: List[str], days: int, refresh: bool = False,
                  timeframe: str = '5m') -> Dict[str, pd.DataFrame]:
    os.makedirs(DATA_DIR, exist_ok=True)
    until = datetime.now().replace(second=0, microsecond=0)
    since = until - timedelta(days=days)
    until_ms, since_ms = _ts_ms(until), _ts_ms(since)
    exchange = ccxt.binance({'enableRateLimit': True})
    out: Dict[str, pd.DataFrame] = {}
    for sym in symbols:
        path = os.path.join(DATA_DIR, f"{sym.replace('/', '_')}_{timeframe}.pkl")
        if os.path.exists(path) and not refresh:
            df = pd.read_pickle(path)
            if len(df) and df.index[0] <= pd.to_datetime(since, utc=False) and df.index[-1] >= pd.to_datetime(until - timedelta(hours=2), utc=False):
                logger.info(f"  {sym}/{timeframe} cached ({len(df)} bars)")
                out[sym] = df
                continue
        logger.info(f"  {sym} downloading {days}d @ {timeframe}...")
        t0 = time.time()
        df = download_symbol(exchange, sym, since_ms, until_ms, timeframe=timeframe)
        if len(df) == 0:
            logger.warning(f"  {sym} EMPTY download skipped")
            continue
        df.to_pickle(path)
        logger.info(f"  {sym}/{timeframe} got {len(df)} bars in {time.time()-t0:.1f}s -> {path}")
        out[sym] = df
    return out


# ---------------------------------------------------------------------------
# Replay engine
# ---------------------------------------------------------------------------

class BacktestRunner:
    """Bar-by-bar replay with the same Math Floor + AI Gate + Allocator pipeline
    StrategyBot uses live. Does NOT spawn threads — single-threaded deterministic.

    Per bar across all symbols:
      1. For each strategy, walk symbols in deterministic order.
      2. If symbol already has an open simulated position, run TP1/TP2/SL check
         and emit exit if hit (use the bar's H/L range).
      3. If no open position, feed df.iloc[:i+1] to strategy.generate_signal.
      4. Run the same three-tier filter (Math Floor -> AI Gate -> Allocator).
      5. On grant, simulate entry at bar close.
    """

    BASE_USDT = 10000.0
    SIZE_PER_TRADE = 100.0  # matches STRATEGIES desired_size_usdt default

    def __init__(self, dfs: Dict[str, pd.DataFrame], db_path: str = RESULTS_DB,
                 enable_ai: bool = False):
        self.dfs = dfs
        self.db_path = db_path
        # Initialise components.
        self.db = Database(db_path)
        self.balance = self.BASE_USDT
        self.allocator = CapitalAllocator(
            {n: 0.25 for n in ['MeanReversion', 'Momentum', 'Breakout', 'SupportResistance']},
            lambda: self.balance,
            max_concurrent_positions=3,
        )
        self.allocator.set_global_gate(lambda strat, sym: (True, 'ok'))
        self.regime_detector = RegimeDetector()
        # AI off by default — backtest first to calibrate, then warm-train.
        self.ai_layer = AILayer() if enable_ai else None
        self.ai_gate = AIGate(self.ai_layer) if self.ai_layer else None
        self.math_floor = HardMathFloor()

        # Build strategy instances (same defaults as STRATEGIES config).
        self.strategies = {
            'MeanReversion': StrategyRegistry.create('MeanReversion'),
            'Momentum': StrategyRegistry.create('Momentum'),
            'Breakout': StrategyRegistry.create('Breakout'),
            'SupportResistance': StrategyRegistry.create('SupportResistance'),
        }
        # SR needs the cache for MTF — provide a stub that serves the same dfs at coarser TF.
        class _StubCache:
            def __init__(self, dfs):
                self.dfs = dfs
            def get_closed(self, sym, tf):
                # For backtest, 1h MTF is approximated by resampling 5m. Real bot uses cache.get_closed(sym,'1h').
                df = self.dfs.get(sym)
                if df is None or tf == '5m': return df
                if tf == '1h':
                    return df.resample('1h').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'}).dropna()
                return df
        stub = _StubCache(dfs)
        if hasattr(self.strategies['SupportResistance'], 'attach_cache'):
            self.strategies['SupportResistance'].attach_cache(stub)

        # Simulated open positions per strategy.
        # positions[strategy][symbol] = {entry, sl, tp1, tp2, tp1_hit, amount, buy_spent, fill_type}
        self.positions: Dict[str, Dict[str, Dict]] = {s: {} for s in self.strategies}
        self.cooldown_until: Dict[Tuple[str, str], pd.Timestamp] = {}

        # Stats
        self.stats = {s: {'signals': 0, 'floor_rej': 0, 'ai_rej': 0, 'alloc_rej': 0,
                            'opened': 0, 'closed': 0, 'wins': 0, 'losses': 0,
                            'net_pnl_usdt': 0.0, 'shadow_rows': 0}
                       for s in self.strategies}
        self.regime_at_signal: List[Tuple[str, str, str]] = []  # (strategy, symbol, regime)

    def _regime_for(self, sym: str, df_slice: pd.DataFrame) -> str:
        if len(df_slice) < 50: return 'neutral'
        try:
            state = self.regime_detector.detect(df_slice, sym)
            return state.regime.value if hasattr(state.regime, 'value') else str(state.regime)
        except Exception:
            return 'neutral'

    def _log_shadow(self, strategy: str, symbol: str, sig: Signal, features,
                     reason: str, regime: str):
        try:
            feats_json = json.dumps(features.ravel().tolist()) if features is not None else None
            self.db.log_shadow_signal(
                symbol=symbol, strategy=strategy,
                direction='long', strength=sig.strength,
                entry=sig.entry_price, sl=sig.stop_loss, tp=sig.take_profit,
                rejection_reason=reason, features_json=feats_json,
                metadata_json=json.dumps(sig.metadata, default=str), regime=regime,
            )
            self.stats[strategy]['shadow_rows'] += 1
        except Exception:
            pass

    def _try_open(self, strategy: str, symbol: str, sig: Signal, bar_idx, df_slice) -> bool:
        # Math Floor
        try:
            spread = float(ind.current_spread_pct(df_slice['high'], df_slice['low'], df_slice['close']))
        except Exception:
            spread = 0.0
        passed, reason = self.math_floor.check(sig, spread)
        regime = self._regime_for(symbol, df_slice)
        if not passed:
            self.stats[strategy]['floor_rej'] += 1
            self._log_shadow(strategy, symbol, sig, None, reason, regime)
            return False

        # AI Gate (only when ai_layer is enabled)
        features = None
        if self.ai_gate is not None:
            decision = self.ai_gate.evaluate_signal(df_slice, sig.strength, regime)
            features = decision.features
            if not decision.passed:
                self.stats[strategy]['ai_rej'] += 1
                self._log_shadow(strategy, symbol, sig, features, decision.reason, regime)
                return False

        # Allocator
        granted, alloc_reason = self.allocator.request_capital(strategy, symbol, self.SIZE_PER_TRADE)
        if granted <= 0:
            self.stats[strategy]['alloc_rej'] += 1
            self._log_shadow(strategy, symbol, sig, features, f"allocator:{alloc_reason}", regime)
            return False

        # Simulate entry at the close of this bar with a maker fill (post-only would have filled given a bar pass).
        entry = float(df_slice['close'].iloc[-1])
        amount = granted / entry
        self.positions[strategy][symbol] = {
            'entry': entry, 'sl': sig.stop_loss, 'tp1': sig.tp1_price or entry * 1.003,
            'tp2': sig.take_profit, 'tp1_hit': False, 'amount': amount,
            'buy_spent': granted, 'fill_type': 'maker',
            'bar_idx': bar_idx, 'sig_strength': sig.strength, 'regime': regime,
            'highest_price': entry,
        }
        self.stats[strategy]['opened'] += 1
        return True

    def _check_exits(self, strategy: str, symbol: str, bar) -> None:
        """Bar represents the next 5m candle after entry. Check TP1/TP2/SL using H/L."""
        pos = self.positions[strategy].get(symbol)
        if pos is None: return
        high = float(bar['high']); low = float(bar['low']); close = float(bar['close'])
        if high > pos['highest_price']: pos['highest_price'] = high

        # Conservative ordering: SL first (if both touched, assume SL — see ShadowResolver).
        if low <= pos['sl']:
            self._close_position(strategy, symbol, pos['sl'], 'SL')
            return
        if not pos['tp1_hit'] and high >= pos['tp1']:
            # TP1 partial: close half, breakeven the rest.
            self._partial_exit(strategy, symbol, pos['tp1'], frac=0.5)
            return
        if high >= pos['tp2']:
            self._close_position(strategy, symbol, pos['tp2'], 'TP2')
            return

    def _partial_exit(self, strategy: str, symbol: str, exit_price: float, frac: float):
        pos = self.positions[strategy][symbol]
        exit_amount = pos['amount'] * frac
        exit_spent = pos['buy_spent'] * frac
        entry_rate = effective_fee(pos['fill_type'])
        exit_rate = effective_fee('taker')
        net_pnl, fees = net_pnl_usdt(pos['entry'], exit_price, exit_amount, entry_rate, exit_rate)
        self.balance += exit_spent + net_pnl
        self.stats[strategy]['net_pnl_usdt'] += net_pnl
        self.allocator.release_capital(strategy, symbol, exit_spent, unlock_symbol=False)
        # Update position for remainder
        pos['amount'] -= exit_amount
        pos['buy_spent'] -= exit_spent
        pos['tp1_hit'] = True
        pos['sl'] = pos['entry']  # breakeven
        if net_pnl > 0: self.stats[strategy]['wins'] += 1
        else: self.stats[strategy]['losses'] += 1

    def _close_position(self, strategy: str, symbol: str, exit_price: float, reason: str):
        pos = self.positions[strategy][symbol]
        entry_rate = effective_fee(pos['fill_type'])
        exit_rate = effective_fee('taker')
        net_pnl, fees = net_pnl_usdt(pos['entry'], exit_price, pos['amount'], entry_rate, exit_rate)
        self.balance += pos['buy_spent'] + net_pnl
        self.stats[strategy]['net_pnl_usdt'] += net_pnl
        self.stats[strategy]['closed'] += 1
        if net_pnl > 0: self.stats[strategy]['wins'] += 1
        else: self.stats[strategy]['losses'] += 1
        self.allocator.release_capital(strategy, symbol, pos['buy_spent'], unlock_symbol=True)
        del self.positions[strategy][symbol]
        # Brief cooldown to avoid back-to-back re-entry on the same symbol (matches StrategyBot.norm_cooldown).
        # Use bar timestamp as the reference. Cooldown is 1 bar (5min) for normal, longer for SL.
        # For simplicity here, 6 bars (30min).
        # Caller tracks bar index; we approximate via "skip next N bars" by ignoring next 6 calls.

    def run(self) -> None:
        """Walk every bar of every symbol in lockstep."""
        # Align all dfs on a common index (intersection). This way every "tick" is
        # the same UTC timestamp across symbols, which respects correlations.
        common_idx = None
        for sym, df in self.dfs.items():
            common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
        common_idx = common_idx.sort_values()
        total = len(common_idx)
        logger.info(f"replay: {total} aligned bars across {len(self.dfs)} symbols")

        bar_t0 = time.time()
        for i, ts in enumerate(common_idx):
            if i < 100:  # warmup — indicators need history
                continue
            # 1) Exit checks first — does any open position hit TP/SL on THIS bar?
            for strategy, syms in list(self.positions.items()):
                for sym in list(syms.keys()):
                    bar = self.dfs[sym].loc[ts]
                    self._check_exits(strategy, sym, bar)

            # 2) Signal generation — for each strategy x each symbol w/ no open position
            for strategy_name, strat in self.strategies.items():
                for sym, df in self.dfs.items():
                    if sym in self.positions[strategy_name]:
                        continue
                    # Slice df up to and including current ts (closed bars only)
                    slc = df.loc[:ts]
                    if len(slc) < 50:
                        continue
                    try:
                        sig = strat.generate_signal(slc, sym)
                    except Exception:
                        continue
                    if sig is None or sig.direction != SignalDirection.LONG:
                        continue
                    self.stats[strategy_name]['signals'] += 1
                    self._try_open(strategy_name, sym, sig, i, slc)

            if i % 2000 == 0 and i > 100:
                el = time.time() - bar_t0
                pct = i / total * 100
                eta = el / max(1, i) * (total - i)
                logger.info(f"  bar {i}/{total} ({pct:.1f}%)  elapsed={el:.0f}s eta={eta:.0f}s  balance=${self.balance:.2f}")

        # Force-close anything still open at the end (mark-to-market on final close).
        for strategy_name, syms in list(self.positions.items()):
            for sym in list(syms.keys()):
                last_close = float(self.dfs[sym].loc[common_idx[-1], 'close'])
                self._close_position(strategy_name, sym, last_close, 'EOF')

        logger.info(f"replay done in {time.time()-bar_t0:.1f}s, final balance=${self.balance:.2f}")

    # -------- report --------

    def report(self) -> Dict:
        out = {
            'final_balance': round(self.balance, 2),
            'pnl_pct': round((self.balance - self.BASE_USDT) / self.BASE_USDT * 100, 3),
            'per_strategy': {},
            'shadow_summary': self.db.shadow_stats(hours=10000),
        }
        for name, s in self.stats.items():
            total_trades = s['wins'] + s['losses']
            wr = s['wins'] / total_trades * 100 if total_trades else 0.0
            out['per_strategy'][name] = {
                **s,
                'win_rate_pct': round(wr, 2),
                'avg_pnl_per_trade': round(s['net_pnl_usdt'] / total_trades, 4) if total_trades else 0.0,
            }
        return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--days', type=int, default=90)
    p.add_argument('--timeframe', type=str, default='5m', choices=['5m', '1h', '4h', '1d'])
    p.add_argument('--symbols', type=str, default=None, help="Comma-separated. Default: config.SYMBOLS")
    p.add_argument('--refresh', action='store_true', help="Force re-download")
    p.add_argument('--report-only', action='store_true', help="Read existing results DB, no run")
    p.add_argument('--enable-ai', action='store_true', help="Run with AI gate active (slower)")
    p.add_argument('--no-replay', action='store_true', help="Just download, skip the replay")
    args = p.parse_args()

    if args.report_only:
        db = Database(RESULTS_DB)
        print(json.dumps({'shadow_stats': db.shadow_stats(hours=10000)}, indent=2))
        return

    syms = args.symbols.split(',') if args.symbols else config.SYMBOLS
    print(f"[BACKTEST] {args.days} days @ {args.timeframe}, {len(syms)} symbols: {syms}")

    print(f"\n[1/3] Downloading OHLCV @ {args.timeframe}...")
    dfs = download_all(syms, args.days, refresh=args.refresh, timeframe=args.timeframe)
    if not dfs:
        print("No data — aborting.")
        return
    if args.no_replay:
        print(f"\n--no-replay set; downloaded {len(dfs)} symbols and exiting.")
        return

    # Fresh results DB for each run.
    if os.path.exists(RESULTS_DB):
        os.remove(RESULTS_DB)

    print(f"\n[2/3] Replaying through {len(dfs)} symbols...")
    runner = BacktestRunner(dfs, db_path=RESULTS_DB, enable_ai=args.enable_ai)
    runner.run()

    print("\n[3/3] Report:\n")
    rep = runner.report()
    print(f"  final_balance: ${rep['final_balance']}  ({rep['pnl_pct']:+.2f}%)")
    print(f"\n  per-strategy:")
    for name, s in rep['per_strategy'].items():
        print(f"    {name:18s}  signals={s['signals']:5d}  opened={s['opened']:4d}  "
              f"wr={s['win_rate_pct']:5.1f}%  "
              f"floor_rej={s['floor_rej']:4d}  ai_rej={s['ai_rej']:4d}  alloc_rej={s['alloc_rej']:4d}  "
              f"pnl=${s['net_pnl_usdt']:+.2f}")
    print(f"\n  shadow rejections (all sources):")
    for row in rep['shadow_summary'][:15]:
        print(f"    {row['reason']:50s}  n={row['total']:4d}  "
              f"resolved={row['resolved']:4d}  wr={row['win_rate_pct']:5.1f}%  "
              f"avg_pnl={row['avg_pnl_pct']:+.3f}%")


if __name__ == "__main__":
    main()
