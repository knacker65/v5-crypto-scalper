"""test_integration_shakedown.py — V5.0 Pre-Flight Integration Crash Test.

Stands up a stripped-down MasterCoordinator-equivalent against a MockBroker that
serves synthetic OHLCV. Forces every interesting code path:

  Scenario A: Hard Math Floor rejects a low-strength signal -> shadow_signals row.
  Scenario B: Forced AI-pass + Capital Allocator grant -> paper trade entered.
  Scenario C: TP1 partial exit -> two-rate fee accounting + allocator partial release.

Prints a Shakedown Report at the end:
  - DB writes succeeded (trades + shadow_signals counts).
  - No threads deadlocked (resolver thread tick count > 0).
  - Allocator math balances within $0.05.

Exits with non-zero status if any invariant fails.
"""
from __future__ import annotations

import os
import sys
import time
import tempfile
import threading
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Force paper + no telegram before importing config-dependent modules.
os.environ['BINANCE_TEST_API_KEY'] = ''
os.environ['BINANCE_TEST_SECRET'] = ''
import config  # noqa
config.FORCE_PAPER = True
config.ENABLE_TELEGRAM = False
config.ENABLE_REGIME_DETECTOR = False  # exercise the regime_detector=None path
# Use a per-run scratch DB to keep the real one clean.
_TEST_DB = os.path.abspath(os.path.join(tempfile.gettempdir(), f"shakedown_{os.getpid()}.db"))
config.DB_FILE = _TEST_DB

from strategy_base import Signal, SignalDirection                                              # noqa: E402
from strategy_bot import StrategyBot, HardMathFloor                                            # noqa: E402
from ai_layer import AILayer, AIGate, AIDecision                                               # noqa: E402
from broker import Broker                                                                       # noqa: E402
from capital_allocator import CapitalAllocator                                                  # noqa: E402
from database import Database                                                                   # noqa: E402
from ohlcv_cache import OHLCVCache                                                              # noqa: E402
import master_coordinator as mc                                                                 # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic data fixtures
# ---------------------------------------------------------------------------

def make_trend(n: int = 200, start: float = 100.0) -> pd.DataFrame:
    """Steady uptrend, intra-bar range kept < 0.10% so Math Floor spread gate
    (max 0.15%) doesn't reject everything."""
    rng = np.random.default_rng(7)
    close = start + np.cumsum(rng.normal(0.05, 0.3, n))
    half_spread = close * rng.uniform(0.00005, 0.0004, n)  # ~0.01–0.08% half-range
    high = close + half_spread
    low = close - half_spread
    volume = rng.uniform(80, 220, n)
    idx = pd.date_range("2025-01-01", periods=n, freq="5min")
    return pd.DataFrame({"open": np.r_[close[0], close[:-1]], "high": high,
                         "low": low, "close": close, "volume": volume}, index=idx)


def make_chop(n: int = 200) -> pd.DataFrame:
    """Tight sideways chop. Tiny bar ranges so spread gate is fine."""
    rng = np.random.default_rng(11)
    close = 100 + rng.normal(0, 0.05, n)
    high = close + 0.02   # 0.02% range
    low = close - 0.02
    volume = rng.uniform(80, 120, n)
    idx = pd.date_range("2025-01-01", periods=n, freq="5min")
    return pd.DataFrame({"open": np.r_[close[0], close[:-1]], "high": high,
                         "low": low, "close": close, "volume": volume}, index=idx)


def make_crash(n: int = 200) -> pd.DataFrame:
    """Mild drift then 8% terminal drop. The drop bar will have very wide spread
    on purpose — used to verify the Math Floor's spread gate rejects it."""
    rng = np.random.default_rng(13)
    base = 100 + np.cumsum(rng.normal(0.03, 0.2, n - 1))
    close = np.r_[base, base[-1] * 0.92]
    half_spread = close * rng.uniform(0.00005, 0.0003, n)
    high = close + half_spread
    low = close - half_spread
    low[-1] = close[-1] * 0.98  # crash bar has wide intra-bar range
    high[-1] = close[-1] * 1.02
    volume = np.r_[rng.uniform(80, 120, n - 1), 600.0]
    idx = pd.date_range("2025-01-01", periods=n, freq="5min")
    return pd.DataFrame({"open": np.r_[close[0], close[:-1]], "high": high,
                         "low": low, "close": close, "volume": volume}, index=idx)


# ---------------------------------------------------------------------------
# MockBroker — drop-in replacement for Broker. Paper-mode semantics + price ladder.
# ---------------------------------------------------------------------------

class MockBroker:
    """MockBroker that serves preloaded dfs and supports paper buy/sell.

    Supports `set_price(symbol, price)` between scenarios so we can drive TP1/TP2/SL.
    """

    def __init__(self, dfs: Dict[str, pd.DataFrame], usdt_balance: float = 10000.0):
        self.dfs = dfs
        self.paper_mode = True
        self.data_exchange = None
        self.sim_balance = {'USDT': usdt_balance}
        self.sim_positions: Dict[str, Dict] = {}
        self._ticker_price: Dict[str, float] = {s: float(df['close'].iloc[-1]) for s, df in dfs.items()}
        self.exchange = None
        self.calls = {'buy': 0, 'sell': 0, 'ticker': 0, 'ohlcv': 0}

    # ----- data API -----

    def fetch_ohlcv(self, symbol, timeframe, limit=200):
        self.calls['ohlcv'] += 1
        df = self.dfs.get(symbol)
        return df.iloc[-limit:].copy() if df is not None else None

    def fetch_ticker(self, symbol):
        self.calls['ticker'] += 1
        return {'last': self._ticker_price.get(symbol, 0.0), 'bid': self._ticker_price.get(symbol, 0.0),
                'ask': self._ticker_price.get(symbol, 0.0)}

    def fetch_balance(self):
        return {'total': dict(self.sim_balance), 'free': dict(self.sim_balance)}

    def fetch_all_tickers(self):
        return {s: self.fetch_ticker(s) for s in self.dfs}

    def enough_liquidity(self, symbol, required_usdt):
        return True

    def set_price(self, symbol, price):
        self._ticker_price[symbol] = float(price)

    # ----- order API (matches Broker signatures, returns dicts tagged with fill_type) -----

    def create_market_buy_order(self, symbol, usdt_amount):
        self.calls['buy'] += 1
        price = self._ticker_price.get(symbol, 100.0)
        amount = usdt_amount / price
        if self.sim_balance['USDT'] < usdt_amount:
            return None
        self.sim_balance['USDT'] -= usdt_amount
        base = symbol.split('/')[0]
        self.sim_balance[base] = self.sim_balance.get(base, 0.0) + amount
        self.sim_positions[symbol] = {'amount': amount, 'entry_price': price}
        return {'id': f'mock-{self.calls["buy"]}', 'price': price, 'cost': usdt_amount,
                'amount': amount, 'filled': amount, 'average': price, 'symbol': symbol,
                'side': 'buy', 'fill_type': 'taker'}

    def create_limit_buy_with_fallback(self, symbol, usdt_amount, limit_price, timeout_sec=10):
        # MockBroker simulates a successful post-only fill at the limit price (maker rebate).
        self.calls['buy'] += 1
        price = float(limit_price)
        amount = usdt_amount / price
        if self.sim_balance['USDT'] < usdt_amount:
            return None
        self.sim_balance['USDT'] -= usdt_amount
        base = symbol.split('/')[0]
        self.sim_balance[base] = self.sim_balance.get(base, 0.0) + amount
        self.sim_positions[symbol] = {'amount': amount, 'entry_price': price}
        return {'id': f'mock-lim-{self.calls["buy"]}', 'price': price, 'cost': usdt_amount,
                'amount': amount, 'filled': amount, 'average': price, 'symbol': symbol,
                'side': 'buy', 'fill_type': 'maker'}

    def create_market_sell_order(self, symbol, amount):
        self.calls['sell'] += 1
        price = self._ticker_price.get(symbol, 100.0)
        revenue = amount * price
        base = symbol.split('/')[0]
        self.sim_balance[base] = max(0.0, self.sim_balance.get(base, 0.0) - amount)
        self.sim_balance['USDT'] += revenue
        return {'id': f'mock-sell-{self.calls["sell"]}', 'price': price, 'cost': revenue,
                'amount': amount, 'filled': amount, 'average': price, 'symbol': symbol,
                'side': 'sell', 'fill_type': 'taker'}

    @property
    def mode_label(self):
        return "MOCK"


# ---------------------------------------------------------------------------
# Test strategy that yields a deterministic signal on demand.
# ---------------------------------------------------------------------------

class ScriptedStrategy:
    """Yields exactly one signal per (symbol, generation) — caller queues them in."""
    def __init__(self, name: str = "Scripted"):
        self._name = name
        self._enabled = True
        self._weight = 1.0
        self._signal_count = 0
        self._queue: Dict[str, List[Signal]] = {}

    def get_name(self): return self._name
    def is_enabled(self): return self._enabled
    def queue(self, symbol: str, sig: Signal): self._queue.setdefault(symbol, []).append(sig)

    def generate_signal(self, df, symbol):
        q = self._queue.get(symbol, [])
        if not q: return None
        return q.pop(0)


# ---------------------------------------------------------------------------
# Shakedown
# ---------------------------------------------------------------------------

def banner(s: str):
    bar = "=" * 70
    print(f"\n{bar}\n  {s}\n{bar}")


def run_shakedown() -> int:
    print(f"shakedown DB: {_TEST_DB}")
    if os.path.exists(_TEST_DB):
        os.remove(_TEST_DB)

    # --- Fixtures ---
    df_trend = make_trend()
    df_chop = make_chop()
    df_crash = make_crash()
    dfs = {'BTC/USDT': df_trend, 'ETH/USDT': df_chop, 'SOL/USDT': df_crash}

    broker = MockBroker(dfs)
    cache = OHLCVCache(broker, default_limit=200, stale_seconds=2.0)
    db = Database(_TEST_DB)
    pool = lambda: float(broker.sim_balance['USDT'])
    allocator = CapitalAllocator({'Scripted': 1.0}, pool, max_concurrent_positions=3)
    allocator.set_global_gate(lambda strat, sym: (True, "ok"))
    ai_layer = AILayer()  # cold model
    ai_gate = AIGate(ai_layer)
    strat = ScriptedStrategy()
    bot = StrategyBot(strategy=strat, symbols=['BTC/USDT', 'ETH/USDT', 'SOL/USDT'],
                       timeframe='5m', broker=broker, ohlcv_cache=cache, allocator=allocator,
                       desired_size_usdt=200.0, tp1_fraction=0.5, breakeven_after_tp1=True,
                       ai_layer=ai_layer, ai_gate=ai_gate, db=db,
                       math_floor=HardMathFloor(min_rr=1.5, max_spread_pct=0.0015, min_strength=0.50))

    failures: List[str] = []

    # ---------------- SCENARIO A: Math Floor rejects ----------------
    banner("Scenario A — Hard Math Floor rejects a low-strength signal")
    sig_a = Signal('Scripted', 'BTC/USDT', SignalDirection.LONG,
                    strength=0.35,  # below the 0.50 floor
                    entry_price=float(df_trend['close'].iloc[-1]),
                    stop_loss=float(df_trend['close'].iloc[-1] * 0.99),
                    take_profit=float(df_trend['close'].iloc[-1] * 1.02),
                    tp1_price=float(df_trend['close'].iloc[-1] * 1.01),
                    metadata={'origin': 'shakedown_A'})
    strat.queue('BTC/USDT', sig_a)
    bot._evaluate('BTC/USDT', df_trend)

    shadow_a = db.get_unresolved_shadow_signals(limit=100)
    print(f"  rejected_floor stat: {bot.stats['rejected_floor']}")
    print(f"  shadow rows after A: {len(shadow_a)}")
    if bot.stats['rejected_floor'] != 1:
        failures.append(f"A: expected 1 floor rejection, got {bot.stats['rejected_floor']}")
    if not shadow_a or 'floor_strength' not in shadow_a[0]['rejection_reason']:
        failures.append(f"A: shadow row missing or wrong reason: {shadow_a}")
    else:
        print(f"  shadow reason: {shadow_a[0]['rejection_reason']}")

    # ---------------- SCENARIO B: AI pass + Allocator grant ----------------
    banner("Scenario B — Mock AI pass + Allocator grants capital")

    # Monkey-patch the AIGate to return a passing decision regardless.
    def passing_decision(df, strength, regime='neutral', extra=None):
        feats = np.zeros((1, 22))
        return AIDecision(True, "ai_pass(mock)", features=feats, predicted_pnl=0.01)
    ai_gate.evaluate_signal = passing_decision  # type: ignore

    entry_b = float(df_trend['close'].iloc[-1])
    sig_b = Signal('Scripted', 'ETH/USDT', SignalDirection.LONG,
                    strength=0.70,
                    entry_price=entry_b,
                    stop_loss=entry_b * 0.99,
                    take_profit=entry_b * 1.03,
                    tp1_price=entry_b * 1.015,
                    metadata={'origin': 'shakedown_B'})
    strat.queue('ETH/USDT', sig_b)
    broker.set_price('ETH/USDT', entry_b)

    balance_before = broker.sim_balance['USDT']
    bot._evaluate('ETH/USDT', df_trend)
    pos_b = bot.positions.get('ETH/USDT')
    print(f"  opened: {bot.stats['opened']}, position present: {pos_b is not None}")
    if pos_b is None:
        failures.append("B: position not opened after AI-pass + allocator grant")
    else:
        print(f"  entry_price={pos_b.entry_price:.4f}, fill_type={pos_b.entry_fill_type}, "
              f"buy_spent={pos_b.buy_spent:.2f}, amount={pos_b.amount:.6f}")
        if pos_b.entry_fill_type != 'maker':
            failures.append(f"B: expected maker fill, got {pos_b.entry_fill_type}")

    balance_after_b = broker.sim_balance['USDT']
    print(f"  USDT balance: {balance_before:.2f} -> {balance_after_b:.2f}")

    # ---------------- SCENARIO C: TP1 partial exit ----------------
    banner("Scenario C — TP1 partial exit (two-rate fee accounting)")
    if pos_b is None:
        failures.append("C: skipped because B failed")
    else:
        # IMPORTANT: capture amount as a VALUE before _monitor_positions mutates pos_b in place.
        original_amount = float(pos_b.amount)
        original_entry = float(pos_b.entry_price)
        tp1_target = float(pos_b.tp1_price)
        tp2_target = float(pos_b.tp2_price)

        # Drive price up to TP1
        broker.set_price('ETH/USDT', tp1_target * 1.001)
        bot._monitor_positions()
        # After TP1: position should still exist with tp1_hit=True, amount halved, SL at breakeven
        pos_after_tp1 = bot.positions.get('ETH/USDT')
        if pos_after_tp1 is not None:
            print(f"  tp1_hit: {pos_after_tp1.tp1_hit}")
            print(f"  remaining amount: {pos_after_tp1.amount:.6f} (was {original_amount:.6f})")
            print(f"  SL moved to: {pos_after_tp1.sl_price:.4f} (entry was {original_entry:.4f})")
        else:
            print("  position vanished — unexpected")
        if pos_after_tp1 is None:
            failures.append("C: position vanished after TP1 (should remain at half-size)")
        elif not pos_after_tp1.tp1_hit:
            failures.append("C: tp1_hit flag not set")
        elif pos_after_tp1.amount > original_amount * 0.51:
            failures.append(f"C: TP1 half-exit didn't reduce amount enough "
                            f"({pos_after_tp1.amount} vs {original_amount})")
        # Now drive to TP2 to close the rest
        broker.set_price('ETH/USDT', tp2_target * 1.001)
        bot._monitor_positions()
        if 'ETH/USDT' in bot.positions:
            failures.append("C: position not fully closed after TP2")
        else:
            print("  TP2 closed remaining; ETH/USDT removed from positions")
        print(f"  stats: opened={bot.stats['opened']}, closed={bot.stats['closed']}, "
              f"wins={bot.stats['wins']}, net_pnl=${bot.stats['net_pnl']:+.4f}")

    # ---------------- Resolver smoke ----------------
    banner("ShadowResolver tick test (no deadlock)")
    cache._cache[('BTC/USDT', '5m')] = (df_trend, time.time(), df_trend.index[-1])
    resolver = mc.ShadowResolver(db, cache, ai_layer, '5m',
                                  poll_seconds=1, max_age_minutes=1,
                                  startup_delay_seconds=0.0)
    resolver.start()
    # Let it run at least one batch (the shadow row from Scenario A may resolve as
    # timeout because no future bars exist beyond the signal timestamp).
    time.sleep(2.5)
    resolver.stop()
    resolver.join(timeout=5.0)
    print(f"  resolver stats: {resolver.stats}")
    if resolver.is_alive():
        failures.append("Resolver: thread did not stop within 5s (possible deadlock)")
    if resolver.stats['checked'] == 0:
        failures.append("Resolver: no rows checked — thread may not have run")

    # ---------------- Allocator-vs-balance drift ----------------
    banner("Allocator math: committed + free == total")
    committed = sum(b.committed_usdt for b in allocator.budgets.values())
    free = broker.sim_balance['USDT']
    base_amts = {k: v for k, v in broker.sim_balance.items() if k != 'USDT'}
    base_value = sum(amt * broker._ticker_price.get(f"{sym}/USDT", 1.0)
                     for sym, amt in base_amts.items())
    total = free + base_value
    print(f"  committed_in_allocator: ${committed:.4f}")
    print(f"  free_usdt:              ${free:.4f}")
    print(f"  base_in_usdt_value:     ${base_value:.4f}")
    print(f"  total estimated:        ${total:.4f}")
    # We don't have an exact baseline because the bot has paid fees + slippage, but the
    # invariant we DO check: after position closed, committed must be 0.
    if committed > 0.05:
        failures.append(f"Allocator drift: ${committed:.4f} committed but no open positions")

    # ---------------- Final Report ----------------
    banner("SHAKEDOWN REPORT")
    print(f"  failures: {len(failures)}")
    for f in failures:
        print(f"    - {f}")
    print(f"  trades rows: {len(db.get_trades(limit=999))}")
    print(f"  shadow rows: {len(db.get_unresolved_shadow_signals(limit=999))} unresolved + "
          f"{len([r for r in db.shadow_stats(hours=24) if r['resolved'] > 0])} resolved-groups")
    print(f"  AIGate stats: {ai_gate.stats if hasattr(ai_gate, 'stats') else '(monkey-patched)'}")
    print(f"  Broker calls: {broker.calls}")

    # cleanup
    try: os.remove(_TEST_DB)
    except Exception: pass

    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(run_shakedown())
