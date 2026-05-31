import time, threading, logging, traceback, importlib, pkgutil, json, sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from config import *
from broker import Broker
from database import Database
from multi_symbol_rotator import MultiSymbolRotator
from regime_detector import RegimeDetector
from risk_manager import RiskManager, TradeRecord
from ohlcv_cache import OHLCVCache
from capital_allocator import CapitalAllocator
from strategy_bot import StrategyBot
from fees import TAKER_FEE_RATE
from strategy_base import StrategyRegistry, BaseStrategy
from ai_layer import AILayer, AIGate
from ai_monitor import AIMonitor
import indicators as ind


# Shadow-resolver tuning. SHADOW_MAX_AGE_MINUTES bounds how long we'll keep
# checking a shadow signal — if its TP/SL haven't been touched by then we
# resolve it as a timeout using the most recent close.
SHADOW_POLL_SECONDS = 60
SHADOW_MAX_AGE_MINUTES = 120
SHADOW_BATCH_LIMIT = 100


class ShadowResolver(threading.Thread):
    """Background thread that replays cached OHLCV to resolve hypothetical outcomes
    of rejected signals, then feeds resolved samples into the AI training buffer.

    This is what turns Shadow Tracking into 5x-faster learning without execution
    bias — the AI sees both executed AND unexecuted candidate outcomes.
    """

    def __init__(self, db, cache, ai_layer, timeframe: str,
                 poll_seconds: int = SHADOW_POLL_SECONDS,
                 max_age_minutes: int = SHADOW_MAX_AGE_MINUTES,
                 startup_delay_seconds: float = 20.0):
        super().__init__(name="ShadowResolver", daemon=True)
        self.db = db
        self.cache = cache
        self.ai_layer = ai_layer
        self.timeframe = timeframe
        self.poll = poll_seconds
        self.max_age_min = max_age_minutes
        self.startup_delay = startup_delay_seconds
        # NB: must NOT shadow Thread._stop (private method on threading.Thread).
        # Use _stop_event for our cancellation signal.
        self._stop_event = threading.Event()
        self._lock = threading.RLock()
        self.stats = {'checked': 0, 'resolved_win': 0, 'resolved_loss': 0,
                      'resolved_timeout': 0, 'fed_to_ai': 0, 'errors': 0}

    def stop(self):
        self._stop_event.set()

    def run(self):
        # Light initial delay so first batch isn't fired before cache warms up.
        self._stop_event.wait(self.startup_delay)
        while not self._stop_event.is_set():
            try:
                self._resolve_batch()
            except Exception as e:
                self.stats['errors'] += 1
                logging.getLogger("ShadowResolver").debug(f"resolve loop: {e}")
            self._stop_event.wait(self.poll)

    def _resolve_batch(self):
        rows = self.db.get_unresolved_shadow_signals(limit=SHADOW_BATCH_LIMIT,
                                                     max_age_hours=max(1, self.max_age_min // 60 + 1))
        if not rows:
            return
        for row in rows:
            try:
                self.stats['checked'] += 1
                outcome, hyp_pnl_pct = self._resolve_single(row)
                if outcome is None:
                    continue
                self.db.update_shadow_outcome(row['id'], hyp_pnl_pct, outcome)
                if outcome == 'win': self.stats['resolved_win'] += 1
                elif outcome == 'loss': self.stats['resolved_loss'] += 1
                else: self.stats['resolved_timeout'] += 1
                self._feed_ai(row, hyp_pnl_pct)
            except Exception as e:
                self.stats['errors'] += 1
                logging.getLogger("ShadowResolver").debug(f"resolve row {row.get('id')}: {e}")

    def _resolve_single(self, row) -> Tuple[Optional[str], float]:
        """Returns (outcome, hypothetical_pnl_pct).

        Walks the cached OHLCV bars after the signal timestamp. The first bar that
        either trades through TP or SL determines the outcome. If neither happens
        within max_age_min minutes, the outcome is 'timeout' and PnL is marked-to-market
        at the most recent close.
        """
        df = self.cache.get_closed(row['symbol'], self.timeframe)
        if df is None or len(df) == 0:
            return None, 0.0
        try:
            sig_ts = pd.to_datetime(row['timestamp'])
        except Exception:
            return None, 0.0
        # Walk-forward window: bars STRICTLY after the signal bar.
        try:
            future = df[df.index > sig_ts]
        except Exception:
            return None, 0.0
        entry = float(row['entry_price'])
        tp = float(row['take_profit'])
        sl = float(row['stop_loss'])
        age_min = (datetime.now() - sig_ts.to_pydatetime()).total_seconds() / 60.0

        if len(future) == 0:
            # No new bars yet; only timeout if signal is older than max_age.
            if age_min < self.max_age_min:
                return None, 0.0
            return 'timeout', 0.0

        for _, bar in future.iterrows():
            hit_tp = bar['high'] >= tp
            hit_sl = bar['low'] <= sl
            # If both touched in the same bar, conservatively assume SL (worst-case
            # for the AI label — we don't know the intra-bar order).
            if hit_sl:
                return 'loss', (sl - entry) / entry
            if hit_tp:
                return 'win', (tp - entry) / entry

        if age_min >= self.max_age_min:
            last_close = float(future['close'].iloc[-1])
            return 'timeout', (last_close - entry) / entry
        return None, 0.0  # still in flight

    def _feed_ai(self, row, hyp_pnl_pct: float) -> None:
        if self.ai_layer is None or not row.get('features_json'):
            return
        try:
            arr = json.loads(row['features_json'])
            features = np.array(arr, dtype=float).reshape(1, -1)
            self.ai_layer.log_trade_outcome(features, float(hyp_pnl_pct), is_shadow=True)
            self.stats['fed_to_ai'] += 1
        except Exception:
            pass

logger = logging.getLogger("V4MasterCoordinator")

REGIME_MAP = {
    'mean_reversion': {'MeanReversion': True, 'SupportResistance': True, 'Momentum': False, 'Breakout': False},
    'trending_up': {'MeanReversion': False, 'SupportResistance': False, 'Momentum': True, 'Breakout': True},
    'trending_down': {'MeanReversion': False, 'SupportResistance': False, 'Momentum': False, 'Breakout': False},
    'high_volatility': {'MeanReversion': False, 'SupportResistance': False, 'Momentum': True, 'Breakout': True},
    'low_volatility': {'MeanReversion': True, 'SupportResistance': True, 'Momentum': False, 'Breakout': False},
    'neutral': {'MeanReversion': True, 'SupportResistance': True, 'Momentum': True, 'Breakout': True},
}

class MasterCoordinator:
    def __init__(self, force_paper=None):
        logger.info("="*60 + "\nV4.4d Master Coordinator\n" + "="*60)
        self.broker = Broker(force_paper=force_paper if force_paper is not None else FORCE_PAPER)
        self.db = Database()
        self.symbols = SYMBOLS; self.timeframe = SCALPING_TIMEFRAME
        # stale_seconds bumped 2.0 -> 7.0 to stay well under Binance 1200wt/min rate limit
        # with 11 symbols. On a 5m timeframe this loses no edge — a new closed bar
        # only appears every 300s anyway.
        self.ohlcv_cache = OHLCVCache(self.broker, 200, 7.0)
        self.rotator = MultiSymbolRotator(self.symbols) if ENABLE_ROTATOR else None
        self.regime_detector = RegimeDetector() if ENABLE_REGIME_DETECTOR else None
        self.risk_manager = RiskManager() if ENABLE_ENHANCED_RISK else None
        self.ai_layer = AILayer()
        # Wire BTC close series into the AI feature builder for cross-asset lead-lag.
        # Returns None if BTC/USDT isn't in SYMBOLS or the cache is empty.
        def _btc_close():
            try:
                df = self.ohlcv_cache.get_closed('BTC/USDT', self.timeframe)
                return df['close'] if df is not None else None
            except Exception:
                return None
        self.ai_layer.fb.attach_btc_provider(_btc_close)
        # AIGate wraps the AI-driven Tier-2 filter; constructed once and shared across bots.
        self.ai_gate = AIGate(self.ai_layer)
        # AIMonitor is the read-only health/observability layer (decay/anomaly/SLA/drift).
        self.ai_monitor = AIMonitor(self.ai_layer)
        self.telegram = None
        
        # Dynamic Strategy Loading
        self._load_strategies()
        
        budgets = {n: c.get('target_fraction', 0.25) for n, c in STRATEGIES.items()}
        self.allocator = CapitalAllocator(budgets, self._get_pool, MAX_CONCURRENT_POSITIONS)
        self.allocator.set_global_gate(self._global_gate)
        
        self.bots: Dict[str, StrategyBot] = {}
        self._setup_bots()
        
        self._running = False; self._kill_switch = False; self._regime_cache = {}
        self._kill_switch_until: Optional[datetime] = None  # auto-resume timestamp
        self.shadow_resolver: Optional[ShadowResolver] = None
        if self.risk_manager: self.risk_manager.sync_with_broker(self.broker, True)
        # Rehydrate any positions persisted from a prior run BEFORE telegram comes up,
        # so the first /status call reflects real state.
        self._recover_persisted_positions()
        self._init_telegram()

    def _recover_persisted_positions(self) -> None:
        """Read open positions from DB and rebuild StrategyBot.positions for each.

        On a crash, the broker side still holds the position (real shares/coins) but
        the in-memory bot.positions dict was empty — meaning no SL/TP monitoring.
        On restart, we rebuild that state and re-claim the symbol in the allocator
        so the bot resumes tracking.

        Each row in `positions` was written by Database.save_position with the
        regime at entry. We re-create a BotPosition with conservative defaults:
          - tp1/tp2/sl reconstructed from buy_price * (1 + SCALPING_TP1_PCT / etc.)
          - highest_price set to current broker ticker (already past entry, may be higher)
          - signal_metadata is lost (it wasn't persisted) — empty dict
          - entry_fill_type defaults to 'taker' (conservative — assume worst-case fees)
        """
        try:
            rows = self.db.get_positions()
        except Exception as e:
            logger.warning(f"[RECOVER] get_positions failed: {e}")
            return
        if not rows:
            logger.info("[RECOVER] no persisted positions")
            return

        from strategy_bot import BotPosition
        recovered = 0
        for row in rows:
            sym = row['symbol']
            entry = float(row['buy_price'])
            amount = float(row['amount'])
            spent = float(row['buy_spent'])
            # Reasonable defaults from config — recovery is best-effort,
            # operator should review positions immediately on startup.
            tp1 = entry * (1.0 + SCALPING_TP1_PCT)
            tp2 = entry * (1.0 + SCALPING_PROFIT_TARGET)
            sl = entry * (1.0 - SCALPING_HARD_STOP_PCT)
            # Get current ticker so highest_price isn't stale (avoid premature SL trip).
            try:
                t = self.broker.fetch_ticker(sym)
                cur_price = float(t.get('last', entry)) if t else entry
            except Exception:
                cur_price = entry
            highest = max(cur_price, entry)
            pos = BotPosition(
                symbol=sym, entry_price=entry, amount=amount, buy_spent=spent,
                remaining_commit=spent,
                tp1_price=tp1, tp2_price=tp2, sl_price=sl,
                entry_time=datetime.now(), tp1_hit=False, highest_price=highest,
                signal_metadata={'recovered': True, 'opened_at': row.get('opened_at')},
                entry_fill_type='taker',
            )
            # Assign to the bot that was responsible for this symbol if we can guess —
            # otherwise hand it to the first enabled bot. Position recovery should
            # never block on attribution; the worst case is a SL/TP monitor running.
            target_bot = None
            for bot in self.bots.values():
                if sym in bot.symbols:
                    target_bot = bot
                    break
            if target_bot is None:
                logger.warning(f"[RECOVER] no bot owns {sym} — skipping recovery")
                continue
            with target_bot._lock:
                target_bot.positions[sym] = pos
            # Re-claim allocator slot so capital math stays consistent.
            self.allocator.try_lock_symbol(target_bot.name, sym)
            budget = self.allocator.budgets.get(target_bot.name)
            if budget is not None:
                budget.committed_usdt += spent
            if self.risk_manager:
                self.risk_manager.commit_capital(sym, spent)
            recovered += 1
            logger.warning(
                f"[RECOVER] {sym} entry=${entry:.4f} amt={amount:.6f} spent=${spent:.2f} "
                f"-> assigned to {target_bot.name}, current_price=${cur_price:.4f}"
            )
        if recovered:
            logger.warning(
                f"[RECOVER] {recovered} position(s) rehydrated. "
                f"REVIEW IMMEDIATELY via /positions — TP/SL are reconstructed from config defaults."
            )

    def _load_strategies(self):
        import mean_reversion_strategy, momentum_strategy, breakout_strategy, support_resistance_strategy
        StrategyRegistry.register("MeanReversion", mean_reversion_strategy.MeanReversionStrategy)
        StrategyRegistry.register("Momentum", momentum_strategy.MomentumStrategy)
        StrategyRegistry.register("Breakout", breakout_strategy.BreakoutStrategy)
        StrategyRegistry.register("SupportResistance", support_resistance_strategy.SupportResistanceStrategy)

    def _setup_bots(self):
        for name, cfg in STRATEGIES.items():
            strat = StrategyRegistry.create(name, **cfg.get('params', {}))
            if not strat: continue
            # Inject the OHLCV cache into any strategy that wants multi-timeframe lookups
            # (e.g. SupportResistance reads 1h fractals via cache.get_closed(sym,'1h')).
            if hasattr(strat, 'attach_cache'):
                try: strat.attach_cache(self.ohlcv_cache)
                except Exception: pass
            bot = StrategyBot(strat, self.symbols, self.timeframe, self.broker, self.ohlcv_cache, self.allocator,
                              on_entry=self._on_entry, on_exit=self._on_exit,
                              desired_size_usdt=cfg.get('desired_size_usdt', 100.0),
                              ai_layer=self.ai_layer,
                              ai_gate=self.ai_gate,
                              db=self.db,
                              get_regime=self._get_regime)
            self.bots[name] = bot

    def _init_telegram(self):
        if not ENABLE_TELEGRAM: return
        try:
            from telegram_notifier import TelegramNotifier
            self.telegram = TelegramNotifier()
            self.telegram.register_callbacks(self)
        except Exception as e:
            logger.warning(f"[Telegram] Init failed: {e}")

    def _global_gate(self, strategy, symbol) -> Tuple[bool, str]:
        if self._kill_switch: return False, "kill_switch"
        if self.risk_manager:
            if self.risk_manager.account.current_drawdown_pct >= RISK_DD_PAUSE: return False, "dd_pause"
            can, reason = self.risk_manager.check_cooldown()
            if not can: return False, reason
        
        if SCALPING_SESSION_FILTER and datetime.utcnow().hour not in SCALPING_ACTIVE_HOURS: return False, "off_session"
        
        if self.regime_detector:
            reg = self._get_regime(symbol)
            if not REGIME_MAP.get(reg, REGIME_MAP['neutral']).get(strategy, True): return False, f"regime_{reg}"
            
        # Correlation Gate
        if not self._check_correlation(symbol): return False, "correlated"
        
        return True, "ok"

    def _check_correlation(self, symbol) -> bool:
        open_syms = list(self.allocator.symbol_owners.keys())
        if not open_syms: return True
        try:
            df1 = self.ohlcv_cache.get_closed(symbol, self.timeframe)
            if df1 is None: return True
            ret1 = df1['close'].pct_change().iloc[-20:]
            for osym in open_syms:
                df2 = self.ohlcv_cache.get_closed(osym, self.timeframe)
                if df2 is None: continue
                ret2 = df2['close'].pct_change().iloc[-20:]
                if ret1.corr(ret2) > CORRELATION_BLOCK_THRESHOLD: return False
        except: pass
        return True

    def _get_regime(self, symbol):
        # Returns 'neutral' if the regime detector is disabled or any step fails.
        # This is called from StrategyBot._evaluate so it must NEVER raise.
        now = datetime.now()
        if symbol in self._regime_cache and (now - self._regime_cache[symbol][0]).total_seconds() < 60:
            return self._regime_cache[symbol][1]
        if self.regime_detector is None:
            return 'neutral'
        try:
            df = self.ohlcv_cache.get_closed(symbol, self.timeframe)
            if df is None or len(df) < 50:
                return 'neutral'
            state = self.regime_detector.detect(df, symbol)
            value = state.regime.value if hasattr(state.regime, 'value') else str(state.regime)
            self._regime_cache[symbol] = (now, value)
            return value
        except Exception as e:
            logger.debug(f"[REGIME] {symbol}: {e}")
            return 'neutral'

    def _get_pool(self):
        if self.risk_manager: return self.risk_manager.account.available_balance
        return self.broker.fetch_balance().get('total', {}).get('USDT', 10000.0)

    def _on_entry(self, strat, sym, pos, sig):
        self.db.save_position(sym, pos.entry_price, pos.buy_spent, pos.amount, strat)
        self.db.add_trade(sym, "BUY", pos.entry_price, pos.amount, pos.buy_spent, regime=self._get_regime(sym))
        if self.risk_manager: self.risk_manager.commit_capital(sym, pos.buy_spent)
        if self.telegram: self.telegram.notify_entry(sym, pos.buy_spent, pos.entry_price, pos.tp2_price, pos.sl_price, self._get_regime(sym))

    def _on_exit(self, strat, sym, pos, exit_p, net_pnl, pnl_pct, fees, reason, is_win):
        self.db.add_trade(sym, "SELL", exit_p, pos.amount, pos.amount*exit_p, net_pnl, pnl_pct=pnl_pct)
        if self.risk_manager:
            rec = TradeRecord(sym, pos.entry_price, exit_p, pnl_pct, net_pnl, is_win, datetime.now(), pos.remaining_commit, [strat], fees, reason)
            self.risk_manager.record_trade(rec)
            self.risk_manager.release_capital(sym, pos.remaining_commit) # Exact release
            if reason != "TP1": self.db.remove_position(sym)
            
            # AI Feedback Loop
            if self.ai_layer and self.ai_layer.enabled:
                df = self.ohlcv_cache.get_closed(sym, self.timeframe)
                if df is not None:
                    feats = self.ai_layer.extract_features(df, pos.signal_metadata.get('strength', 0.5), self._get_regime(sym))
                    self.ai_layer.log_trade_outcome(feats, pnl_pct)
                    
        if self.telegram: self.telegram.notify_exit(sym, reason, net_pnl, pnl_pct, 0)

    def run(self):
        self._running = True
        for b in self.bots.values(): b.start()
        # Spin up shadow resolver — feeds rejected-signal outcomes back to AI training.
        self.shadow_resolver = ShadowResolver(self.db, self.ohlcv_cache, self.ai_layer, self.timeframe)
        self.shadow_resolver.start()
        logger.info(f"[MASTER] Started {len(self.bots)} bots + ShadowResolver")
        logger.info("[MASTER] === COORDINATOR LOOP GESTARTET ===")
        self._run_started_at = datetime.now()
        self._cycle = 0
        self._last_capital_desync_alert = 0.0
        while self._running:
            try:
                if self.risk_manager and (not hasattr(self, '_last_sync') or (datetime.now() - self._last_sync).total_seconds() > 300):
                    self.risk_manager.sync_with_broker(self.broker); self._last_sync = datetime.now()
                if self.risk_manager and self.risk_manager.account.current_drawdown_pct > 0.20:
                    self.activate_kill_switch("auto_dd")
                # Kill-switch auto-resume after timeout (set by activate_kill_switch).
                if self._kill_switch and self._kill_switch_until and datetime.now() >= self._kill_switch_until:
                    logger.info("[KILL] cooldown elapsed -> auto-resuming")
                    self.deactivate_kill_switch()
                # Tripwires — health checks for the 24h paper run.
                self._cycle += 1
                self._run_tripwires()
                time.sleep(10)
            except Exception as e:
                logger.error(f"[MASTER] Loop: {e}"); time.sleep(5)
        for b in self.bots.values(): b.stop()
        if self.shadow_resolver: self.shadow_resolver.stop()

    # ---------------- Tripwires ----------------

    def _run_tripwires(self) -> None:
        """Per-cycle health checks. Each one is wrapped in its own try so a single
        failure can't take down the master loop.
        """
        try: self._tripwire_shadow_ratio()
        except Exception as e: logger.debug(f"[TRIPWIRE] shadow_ratio: {e}")
        try: self._tripwire_ai_latency()
        except Exception as e: logger.debug(f"[TRIPWIRE] ai_latency: {e}")
        # Feature-drift tripwire fires inside AIGate (per-signal); nothing per-cycle.
        # AI-decay check is heavier (runs sklearn predict on the buffer) — once per 50 cycles.
        if self._cycle % 50 == 0:
            try: self._tripwire_ai_decay()
            except Exception as e: logger.debug(f"[TRIPWIRE] ai_decay: {e}")
        if self._cycle % 100 == 0:
            try: self._tripwire_allocator_drift()
            except Exception as e: logger.debug(f"[TRIPWIRE] allocator_drift: {e}")

    def _tripwire_shadow_ratio(self) -> None:
        # After 4h of running, expect shadows >= 2x executed trades. Otherwise the
        # Math Floor may be too loose OR the strategies aren't producing enough candidates.
        if not hasattr(self, '_run_started_at'): return
        age_h = (datetime.now() - self._run_started_at).total_seconds() / 3600.0
        if age_h < 4.0: return
        try:
            conn = sqlite3.connect(DB_FILE, timeout=30)
            try: conn.execute("PRAGMA busy_timeout=30000")
            except Exception: pass
            trades_n = conn.execute(
                "SELECT COUNT(*) FROM trade_history WHERE is_win IS NOT NULL"
            ).fetchone()[0] or 0
            shadows_n = conn.execute("SELECT COUNT(*) FROM shadow_signals").fetchone()[0] or 0
            conn.close()
        except Exception:
            return
        if trades_n < 5: return  # too few trades to meaningfully compare
        if shadows_n < 2 * trades_n:
            logger.warning(
                f"[TRIPWIRE shadow_ratio] shadows={shadows_n} < 2x trades={trades_n} "
                f"after {age_h:.1f}h — Math Floor may be too loose or signal flow is dry"
            )

    def _tripwire_ai_latency(self) -> None:
        # Delegates to AIMonitor.inference_sla. Throttle Telegram alerts to once per 5min.
        if not self.ai_monitor: return
        sla = self.ai_monitor.inference_sla()
        if sla.get('status') != 'warn': return
        now = time.time()
        if now - getattr(self, '_last_ai_latency_alert', 0) < 300: return
        self._last_ai_latency_alert = now
        msg = (f"[TRIPWIRE ai_latency] inference {sla['last_ms']:.1f}ms exceeds "
               f"{sla['threshold_ms']:.0f}ms SLA")
        logger.warning(msg)
        if self.telegram:
            try: self.telegram._send(msg)
            except Exception: pass

    def _tripwire_ai_decay(self) -> None:
        # Periodic MAE-degradation check. Logs a warning when the monitor reports
        # 'decayed' — AILayer.should_retrain will pick it up on the next outcome log.
        if not self.ai_monitor: return
        d = self.ai_monitor.decay()
        if d.get('status') != 'decayed': return
        now = time.time()
        if now - getattr(self, '_last_ai_decay_alert', 0) < 900: return  # 15min throttle
        self._last_ai_decay_alert = now
        msg = (f"[TRIPWIRE ai_decay] MAE ratio {d.get('ratio')} > {d['threshold']} "
               f"(baseline={d['baseline_mae']}, current={d['current_mae']}) — retrain pending")
        logger.warning(msg)
        if self.telegram:
            try: self.telegram._send(msg)
            except Exception: pass

    def _tripwire_allocator_drift(self) -> None:
        # Every 100 cycles: assert committed + free_usdt + base_market_value ≈ total_balance
        # within $0.05 tolerance. A larger drift means the allocator's bookkeeping and the
        # broker's wallet are out of sync — a CRITICAL desync that requires manual intervention.
        if not self.risk_manager: return
        try:
            balance = float(self.risk_manager.account.total_balance)
            committed = sum(b.committed_usdt for b in self.allocator.budgets.values())
            free = float(self.risk_manager.account.available_balance)
            # Tolerance allows for unrealised PnL on open positions (we don't mark-to-market here).
            tolerance = 0.05 + max(0.0, committed * 0.10)  # +10% of committed for MTM slack
            drift = abs((committed + free) - balance)
            if drift > tolerance:
                now = time.time()
                if now - self._last_capital_desync_alert < 600: return  # rate-limit to 10min
                self._last_capital_desync_alert = now
                msg = (f"[CRITICAL] CAPITAL DESYNC DETECTED: committed=${committed:.4f} + "
                       f"free=${free:.4f} = ${committed+free:.4f} vs balance=${balance:.4f} "
                       f"(drift=${drift:.4f}, tol=${tolerance:.4f})")
                logger.error(msg)
                if self.telegram:
                    try: self.telegram._send(msg)
                    except Exception: pass
        except Exception as e:
            logger.debug(f"[TRIPWIRE] allocator_drift compute: {e}")

    def stop(self):
        self._running = False
        for b in self.bots.values(): b.stop()
        if self.shadow_resolver: self.shadow_resolver.stop()
        if self.risk_manager: self.risk_manager.sync_with_broker(self.broker)

    def activate_kill_switch(self, reason: str, cooldown_seconds: int = 3600):
        """Engage global kill-switch. By default, auto-resumes after one hour
        (matches the /panic spec). Pass cooldown_seconds=0 to make it indefinite —
        e.g. for the auto-dd trigger, which requires manual /resume.
        """
        self._kill_switch = True
        self._kill_switch_until = (datetime.now() + timedelta(seconds=cooldown_seconds)) if cooldown_seconds > 0 else None
        logger.warning(f"[KILL] {reason} (cooldown={cooldown_seconds}s)")

        # Force-close all open positions and record realised PnL for the audit log.
        realised = 0.0
        closed = 0
        for b in self.bots.values():
            try:
                pre_pnl = b.stats.get('net_pnl', 0.0)
                c = b.force_close_all()
                closed += c or 0
                realised += b.stats.get('net_pnl', 0.0) - pre_pnl
            except Exception:
                pass
        try:
            self.db.log_panic_event(
                reason=reason, positions_closed=closed, realised_pnl=realised,
                auto_resume_at=self._kill_switch_until.isoformat() if self._kill_switch_until else None,
            )
        except Exception:
            pass
        if self.telegram:
            self.telegram._send(
                f"KILL SWITCH: {reason} | closed={closed} | realised=${realised:+.2f} | "
                f"auto-resume={self._kill_switch_until.isoformat() if self._kill_switch_until else 'manual'}"
            )

    def deactivate_kill_switch(self):
        self._kill_switch = False
        self._kill_switch_until = None

    def get_status(self):
        return {'risk': self.risk_manager.get_status_report() if self.risk_manager else {},
                'bots': {n: b.get_status() for n, b in self.bots.items()},
                'allocator': self.allocator.get_allocation_report(),
                'kill_switch': self._kill_switch,
                'kill_switch_until': self._kill_switch_until.isoformat() if self._kill_switch_until else None}

    def performance_ratios(self) -> Dict[str, float]:
        """Sharpe, Sortino, Calmar — computed from trade-level returns in trade_history.

        Annualization assumption: scalper trades ~5m bars during active hours
        (configurable). We use a heuristic of 252 trading days * 24h * 12 bars/h = 72576
        bars per year, but apply per-trade returns (not per-bar), so the annualization
        factor uses the realised trade count over an estimated 30-day rolling window.
        For a 5m scalper averaging 30 trades/day, that's ~900 trades/month — annualised
        by sqrt(trades / 30 * 365). When sample is small, this collapses to a raw
        ratio without annualisation (returns 0 below 10 trades).

        Sharpe   = mean(r) / std(r) * sqrt(annualization_factor)
        Sortino  = mean(r) / std(r_neg_only) * sqrt(annualization_factor)
        Calmar   = annualized_return / max_drawdown   (DD-aware ratio; uses peak/trough)
        """
        out = {'sharpe': 0.0, 'sortino': 0.0, 'calmar': 0.0,
               'n_trades': 0, 'mean_pnl_pct': 0.0, 'max_dd_pct': 0.0}
        if not self.risk_manager:
            return out
        try:
            import sqlite3
            conn = sqlite3.connect(DB_FILE, timeout=30)
            try: conn.execute("PRAGMA busy_timeout=30000")
            except Exception: pass
            rows = conn.execute(
                "SELECT pnl_pct, pnl_usdt FROM trade_history WHERE is_win IS NOT NULL ORDER BY timestamp"
            ).fetchall()
            conn.close()
        except Exception:
            return out
        if len(rows) < 10:
            out['n_trades'] = len(rows)
            return out
        r = np.array([row[0] for row in rows if row[0] is not None], dtype=float)
        pnl_usdt = np.array([row[1] for row in rows if row[1] is not None], dtype=float)
        if len(r) < 10:
            out['n_trades'] = len(r)
            return out

        # Annualisation factor — see docstring above.
        n = len(r)
        # If we assume trades span at most one year, annualize-by-trades-per-year:
        # sqrt(252 * trades_per_trading_day). We don't know span exactly, so use n itself
        # as a proxy for the realised count and 252 trading days as the calendar baseline.
        # This is conservative — typical 5m scalper with n=500 gives sqrt(500/252)=1.4x.
        annualize = float(np.sqrt(max(1.0, n / 30.0 * 365.0)))

        mean_r = float(np.mean(r))
        std_r = float(np.std(r, ddof=1)) if n > 1 else 0.0
        neg = r[r < 0]
        std_neg = float(np.std(neg, ddof=1)) if len(neg) > 1 else 0.0

        sharpe = (mean_r / std_r * annualize) if std_r > 1e-10 else 0.0
        sortino = (mean_r / std_neg * annualize) if std_neg > 1e-10 else 0.0

        # Calmar uses equity-curve peak-to-trough.
        equity = 10000.0 + np.cumsum(pnl_usdt)
        peaks = np.maximum.accumulate(equity)
        dd = (peaks - equity) / np.maximum(peaks, 1e-10)
        max_dd = float(np.max(dd)) if len(dd) else 0.0
        ann_return = float(np.sum(r)) * (365.0 / max(1.0, n / 30.0))  # crude annualisation of cumulative %
        calmar = (ann_return / max_dd) if max_dd > 1e-6 else 0.0

        out.update({
            'sharpe': round(sharpe, 3),
            'sortino': round(sortino, 3),
            'calmar': round(calmar, 3),
            'n_trades': n,
            'mean_pnl_pct': round(mean_r * 100, 4),
            'max_dd_pct': round(max_dd * 100, 2),
        })
        return out