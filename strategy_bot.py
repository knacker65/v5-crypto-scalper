import threading, time, logging, traceback, json
from datetime import datetime
from typing import Dict, List, Optional, Callable, Tuple
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from strategy_base import BaseStrategy, Signal, SignalDirection
from ohlcv_cache import OHLCVCache
from capital_allocator import CapitalAllocator
from fees import net_pnl_usdt, TAKER_FEE_RATE, effective_fee, MAKER_FEE_RATE, DEFAULT_SLIPPAGE_PCT
import indicators as ind
from config import TRAILING_STOP_ATR_MULT, TRAILING_STOP_ACTIVATE_RR, AI_MIN_PNL_PRED_THRESHOLD


class HardMathFloor:
    """Three regime-agnostic rejection rules — always on, even during AI cold-start.

    These are universal trading-physics filters, not strategy parameters:
      1. min_rr        — sub-1.5 R:R is mathematically doomed long-term.
      2. max_spread    — wider than 0.15% and slippage + fees eat the edge.
      3. min_strength  — bottom-noise filter; keeps the viable bell curve intact
                         for the AI regressor to study (Phase 2 design).
    """
    def __init__(self, min_rr: float = 1.5, max_spread_pct: float = 0.0015, min_strength: float = 0.50):
        self.min_rr = min_rr
        self.max_spread = max_spread_pct
        self.min_strength = min_strength

    def check(self, signal: Signal, current_spread_pct: float) -> Tuple[bool, str]:
        rr = signal.risk_reward_ratio()
        if rr < self.min_rr:
            return False, f"floor_rr<{self.min_rr:.1f}(got {rr:.2f})"
        if current_spread_pct > self.max_spread:
            return False, f"floor_spread>{self.max_spread:.4f}(got {current_spread_pct:.4f})"
        if signal.strength < self.min_strength:
            return False, f"floor_strength<{self.min_strength:.2f}(got {signal.strength:.2f})"
        return True, "ok"

logger = logging.getLogger("V4StrategyBot")

@dataclass
class BotPosition:
    symbol: str; entry_price: float; amount: float; buy_spent: float; remaining_commit: float
    tp1_price: float; tp2_price: float; sl_price: float; entry_time: datetime
    tp1_hit: bool = False; highest_price: float = 0.0
    signal_metadata: Dict = field(default_factory=dict)
    entry_fill_type: str = 'taker'  # 'maker' / 'taker' / 'paper' — drives exact fee accounting on exit

class StrategyBot:
    def __init__(self, strategy, symbols, timeframe, broker, ohlcv_cache, allocator,
                 on_entry=None, on_exit=None, on_error=None, sl_cooldown=180, normal_cooldown=60,
                 desired_size_usdt=100.0, tp1_fraction=0.5, breakeven_after_tp1=True, ai_layer=None,
                 db=None, math_floor: Optional[HardMathFloor] = None,
                 get_regime: Optional[Callable[[str], str]] = None,
                 ai_gate=None):
        self.strategy = strategy; self.name = strategy.get_name()
        self.symbols = symbols; self.timeframe = timeframe
        self.broker = broker; self.cache = ohlcv_cache; self.allocator = allocator
        self.on_entry = on_entry; self.on_exit = on_exit; self.on_error = on_error
        self.sl_cool = sl_cooldown; self.norm_cool = normal_cooldown
        self.desired_size = desired_size_usdt; self.tp1_frac = tp1_fraction; self.be_tp1 = breakeven_after_tp1
        self.ai_layer = ai_layer
        # Phase 2.4 wiring — db for shadow logging, math_floor always-on filter, get_regime callback.
        # AIGate is constructed lazily here if the caller didn't pass one in — keeps
        # backwards-compat for any caller using the V4.4d kwargs.
        self.db = db
        self.math_floor = math_floor or HardMathFloor()
        self.get_regime = get_regime  # injected by MasterCoordinator; returns regime string for symbol
        if ai_gate is None and ai_layer is not None:
            try:
                from ai_layer import AIGate
                ai_gate = AIGate(ai_layer)
            except Exception:
                ai_gate = None
        self.ai_gate = ai_gate
        self.positions: Dict[str, BotPosition] = {}
        self.last_trade_time = {}; self.last_sl_time = {}
        self._running = False; self._thread = None; self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self.stats = {'signals': 0, 'opened': 0, 'closed': 0, 'wins': 0, 'losses': 0,
                       'net_pnl': 0.0, 'denied': 0, 'errors': 0,
                       'rejected_floor': 0, 'rejected_ai': 0, 'rejected_allocator': 0}

    def start(self):
        if self._running: return
        self._running = True; self._stop_event.clear()
        self.cache.reset_worker(self.name)
        self._thread = threading.Thread(target=self._loop, daemon=True); self._thread.start()

    def stop(self):
        self._running = False; self._stop_event.set()
        if self._thread: self._thread.join(timeout=5.0)

    def _loop(self):
        self._stop_event.wait(2.0)
        while self._running:
            try:
                if not self.strategy.is_enabled():
                    self._stop_event.wait(10.0); continue
                self._monitor_positions()
                for sym in self.symbols:
                    if not self._running or sym in self.positions or self._in_cooldown(sym): continue
                    has_new, df = self.cache.has_new_closed_bar(self.name, sym, self.timeframe)
                    if not has_new or df is None: continue
                    self._evaluate(sym, df)
                self._stop_event.wait(min(5.0, max(1.0, 300 - (time.time() % 300))))
            except Exception as e:
                self.stats['errors'] += 1; logger.error(f"[BOT {self.name}] Loop: {e}\n{traceback.format_exc()}")
                self._stop_event.wait(5.0)

    def _in_cooldown(self, sym):
        now = datetime.now()
        if self.last_sl_time.get(sym) and (now - self.last_sl_time[sym]).total_seconds() < self.sl_cool: return True
        if self.last_trade_time.get(sym) and (now - self.last_trade_time[sym]).total_seconds() < self.norm_cool: return True
        return False

    def _evaluate(self, sym, df):
        try:
            sig = self.strategy.generate_signal(df, sym)
        except Exception:
            return
        if not sig or sig.direction != SignalDirection.LONG:
            return
        self.stats['signals'] += 1

        # Look up the regime (used for shadow metadata AND AI features). NEVER raises.
        try:
            regime = sig.metadata.get('regime') or (self.get_regime(sym) if self.get_regime else 'neutral')
        except Exception:
            regime = 'neutral'

        # --- TIER 1: Hard Math Floor (always on, regime-agnostic) ---
        try:
            spread_pct = float(ind.current_spread_pct(df['high'], df['low'], df['close']))
        except Exception:
            spread_pct = 0.0
        passed, reason = self.math_floor.check(sig, spread_pct)
        if not passed:
            self.stats['rejected_floor'] += 1
            # Build features defensively for shadow logging (best-effort).
            features = None
            if self.ai_layer is not None:
                try: features = self.ai_layer.extract_features(df, sig.strength, regime)
                except Exception: features = None
            self._log_shadow(sym, sig, features, reason, regime)
            return

        # --- TIER 2: AI Gate (handles feature extraction + anomaly + pnl prediction
        #     in a single call). Pass-through on cold model / failure. ---
        ai_features = None
        if self.ai_gate is not None:
            decision = self.ai_gate.evaluate_signal(df, sig.strength, regime)
            ai_features = decision.features
            if not decision.passed:
                self.stats['rejected_ai'] += 1
                self._log_shadow(sym, sig, ai_features, decision.reason, regime)
                return

        # --- TIER 3: Capital Allocator ---
        granted, alloc_reason = self.allocator.request_capital(self.name, sym, self.desired_size)
        if granted <= 0:
            self.stats['denied'] += 1
            self.stats['rejected_allocator'] += 1
            self._log_shadow(sym, sig, ai_features, f"allocator:{alloc_reason}", regime)
            return

        self._execute_entry(sym, sig, granted)

    def _log_shadow(self, symbol, sig: Signal, features, reason: str, regime: str) -> None:
        """Persist a rejected signal so the AI can learn from its hypothetical outcome.

        Best-effort — never raises. Skipped silently if db isn't wired.
        """
        if self.db is None:
            return
        try:
            feats_json = json.dumps(features.ravel().tolist()) if features is not None else None
            # signal.metadata may contain non-JSON-safe types — coerce defensively.
            try:
                meta_json = json.dumps(sig.metadata, default=str)
            except Exception:
                meta_json = None
            self.db.log_shadow_signal(
                symbol=symbol,
                strategy=self.name,
                direction=sig.direction.value if hasattr(sig.direction, 'value') else str(sig.direction),
                strength=sig.strength,
                entry=sig.entry_price,
                sl=sig.stop_loss,
                tp=sig.take_profit,
                rejection_reason=reason,
                features_json=feats_json,
                metadata_json=meta_json,
                regime=regime,
            )
        except Exception:
            pass

    def _execute_entry(self, sym, sig, size):
        try:
            if not self.broker.enough_liquidity(sym, size):
                self.allocator.release_capital(self.name, sym, size, True); return
            
            # Try Limit Order Fallback
            order = self.broker.create_limit_buy_with_fallback(sym, size, sig.entry_price, timeout_sec=10)
            if not order:
                self.allocator.release_capital(self.name, sym, size, True); return
                
            entry_price = float(order.get('average') or order.get('price') or sig.entry_price)
            amount = float(order.get('filled') or order.get('amount') or (size / entry_price))
            fill_type = order.get('fill_type', 'taker')

            pos = BotPosition(sym, entry_price, amount, size, size, sig.tp1_price or entry_price*1.003,
                              sig.take_profit, sig.stop_loss, datetime.now(),
                              highest_price=entry_price, signal_metadata=sig.metadata,
                              entry_fill_type=fill_type)
            with self._lock:
                self.positions[sym] = pos; self.last_trade_time[sym] = datetime.now()
            self.stats['opened'] += 1
            if self.on_entry: self.on_entry(self.name, sym, pos, sig)
        except Exception as e:
            self.stats['errors'] += 1
            self.allocator.release_capital(self.name, sym, size, True)

    def _monitor_positions(self):
        for sym in list(self.positions.keys()):
            try:
                pos = self.positions[sym]
                ticker = self.broker.fetch_ticker(sym)
                if not ticker: continue
                price = float(ticker.get('last', 0))
                if price <= 0: continue
                
                if price > pos.highest_price: pos.highest_price = price

                # Chandelier ATR trailing stop. Activates once the position has either
                # banked partial profits (TP1) or reached >=1.5R unrealised.
                # Formula: trail = highest_price - ATR * TRAILING_STOP_ATR_MULT
                # Proof: as highest_price climbs while ATR stays bounded, trail rises
                # monotonically; the `if trail_sl > pos.sl_price` guard ensures we never
                # widen the stop, only tighten it.
                risk = pos.entry_price - pos.sl_price
                current_rr = (price - pos.entry_price) / risk if risk > 0 else 0
                if pos.tp1_hit or current_rr >= TRAILING_STOP_ACTIVATE_RR:
                    try:
                        df_atr = self.cache.get_closed(sym, self.timeframe)
                        if df_atr is not None and len(df_atr) >= 15:
                            atr = ind.current_atr(df_atr['high'], df_atr['low'], df_atr['close'], 14)
                        else:
                            atr = 0.0
                    except Exception:
                        atr = 0.0
                    if atr > 0:
                        trail_sl = pos.highest_price - atr * TRAILING_STOP_ATR_MULT
                    else:
                        # Fallback: 0.4% fixed trail from peak when ATR unavailable.
                        trail_sl = pos.highest_price * (1 - 0.004)
                    if trail_sl > pos.sl_price: pos.sl_price = trail_sl

                if not pos.tp1_hit and price >= pos.tp1_price:
                    self._execute_exit(sym, price, pos.amount * self.tp1_frac, pos.buy_spent * self.tp1_frac, "TP1", False)
                    continue
                if price >= pos.tp2_price:
                    self._execute_exit(sym, price, pos.amount, pos.remaining_commit, "TP2", True)
                    continue
                if price <= pos.sl_price:
                    self._execute_exit(sym, price, pos.amount, pos.remaining_commit, "SL", True)
                    with self._lock: self.last_sl_time[sym] = datetime.now()
            except Exception as e:
                self.stats['errors'] += 1

    def _execute_exit(self, sym, mkt_price, amount, commit_to_release, reason, close_pos):
        try:
            order = self.broker.create_market_sell_order(sym, amount)
            if not order: return
            pos = self.positions.get(sym)
            if not pos: return
            
            exit_p = float(order.get('average') or order.get('price') or mkt_price)
            exit_fill_type = order.get('fill_type', 'taker')
            # Exact fee accounting: use entry-side and exit-side rates separately.
            # Entry was tagged at fill time (maker rebate if post-only filled passively).
            # Exit is currently always a market sell, so it pays taker.
            entry_rate = effective_fee(pos.entry_fill_type)
            exit_rate = effective_fee(exit_fill_type)
            net_pnl, fees = net_pnl_usdt(pos.entry_price, exit_p, amount, entry_rate, exit_rate)
            pnl_pct = (exit_p - pos.entry_price) / pos.entry_price
            is_win = net_pnl > 0
            
            with self._lock:
                if is_win: self.stats['wins'] += 1
                else: self.stats['losses'] += 1
                self.stats['net_pnl'] += net_pnl
                if close_pos: self.stats['closed'] += 1

            self.allocator.release_capital(self.name, sym, commit_to_release, close_pos)
            if self.on_exit: self.on_exit(self.name, sym, pos, exit_p, net_pnl, pnl_pct, fees, reason, is_win)
            
            if close_pos:
                with self._lock: self.positions.pop(sym, None)
            else:
                with self._lock:
                    pos.tp1_hit = True; pos.amount -= amount
                    pos.remaining_commit -= commit_to_release
                    if self.be_tp1: pos.sl_price = pos.entry_price
        except Exception as e:
            self.stats['errors'] += 1

    def force_close_all(self):
        closed = 0
        for sym in list(self.positions.keys()):
            pos = self.positions[sym]
            ticker = self.broker.fetch_ticker(sym)
            price = float(ticker.get('last', pos.entry_price))
            self._execute_exit(sym, price, pos.amount, pos.remaining_commit, "FORCE", True)
            closed += 1
        return closed

    def get_status(self):
        with self._lock:
            return {'name': self.name, 'enabled': self.strategy.is_enabled(), 'running': self._running, 'stats': self.stats, 'positions': {s: p.__dict__ for s, p in self.positions.items()}}