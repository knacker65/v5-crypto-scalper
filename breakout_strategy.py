import logging
from typing import Optional, Dict, Any
from strategy_base import BaseStrategy, Signal, SignalDirection
import indicators as ind

logger = logging.getLogger("V4Strategy.Breakout")


class BreakoutStrategy(BaseStrategy):
    """TTM-squeeze breakout with dual-path entry.

    Path A (squeeze release): was_squeeze AND not squeeze_now AND price > upper_bb.
        Requires prior squeeze duration >= min_squeeze_bars. Fires immediately.

    Path B (direct break): price > upper_bb * (1 + break_buffer), no prior squeeze.
        Does NOT fire on the break bar. Stores a pending_retest record; the next bars
        must produce a pullback into [breakout_price * (1 - tol), * (1 + tol)] AND
        close bullish AND close back above breakout_price, all within retest_window
        bars, before the signal is emitted.

    Both paths additionally require: volume_ratio >= vol_mult, adx >= adx_min,
    adx_slope > 0 (trend strength still building).

    Each StrategyBot runs on a single thread, so per-strategy dicts
    (_squeeze_active, _pending_retest) do not need locking — they are only touched
    from this strategy's thread. This mirrors the V4.4d convention.
    """

    def __init__(
        self,
        enabled: bool = True,
        weight: float = 1.0,
        bb_period: int = 20,
        bb_std: float = 2.0,
        kc_period: int = 20,
        kc_mult: float = 1.5,
        squeeze_lookback: int = 50,
        volume_multiplier: float = 2.0,
        tp_atr_mult: float = 2.5,
        sl_atr_mult: float = 1.5,
        adx_min: float = 25.0,
        min_squeeze_bars: int = 6,
        retest_window_bars: int = 4,
        retest_tolerance: float = 0.002,
        break_buffer: float = 0.002,
        **kwargs: Any,
    ):
        super().__init__("Breakout", enabled, weight)
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.kc_period = kc_period
        self.kc_mult = kc_mult
        self.squeeze_lb = squeeze_lookback
        self.vol_mult = volume_multiplier
        self.tp_mult = tp_atr_mult
        self.sl_mult = sl_atr_mult
        self.adx_min = adx_min
        self.min_squeeze_bars = min_squeeze_bars
        self.retest_window = retest_window_bars
        self.retest_tol = retest_tolerance
        self.break_buffer = break_buffer
        self._squeeze_active: Dict[str, bool] = {}
        self._pending_retest: Dict[str, Dict[str, Any]] = {}

    def generate_signal(self, df, symbol) -> Optional[Signal]:
        if not self._enabled or not self._validate_dataframe(df):
            return None
        c, h, l, v, o = df['close'], df['high'], df['low'], df['volume'], df['open']
        price = c.iloc[-1]

        upper_bb, _, _ = ind.bollinger_bands(c, self.bb_period, self.bb_std)
        ub = upper_bb.iloc[-1]
        squeeze_now = bool(
            ind.ttm_squeeze(h, l, c, self.bb_period, self.bb_std, self.kc_period, self.kc_mult).iloc[-1]
        )
        was_squeeze = self._squeeze_active.get(symbol, False)
        self._squeeze_active[symbol] = squeeze_now

        # ----- Path A: squeeze release -----
        squeeze_release = was_squeeze and (not squeeze_now) and price > ub
        squeeze_bars_prior = 0
        if squeeze_release:
            # Measure the squeeze that just ended, i.e. count consecutive True bars ending at -2.
            squeeze_bars_prior = ind.squeeze_duration(
                h, l, c, self.bb_period, self.bb_std, self.kc_period, self.kc_mult, end_idx=-2
            )
        path_a = squeeze_release and squeeze_bars_prior >= self.min_squeeze_bars

        # ----- Path B: resolve any pending retest from prior bars -----
        path_b = False
        if symbol in self._pending_retest:
            pend = self._pending_retest[symbol]
            pend['bars_left'] -= 1
            bp = pend['price']
            lo_band = bp * (1 - self.retest_tol)
            hi_band = bp * (1 + self.retest_tol)
            pullback = lo_band <= l.iloc[-1] <= hi_band
            bullish_close = price > o.iloc[-1]
            above_breakout = price > bp
            if pullback and bullish_close and above_breakout:
                path_b = True
                del self._pending_retest[symbol]
            elif pend['bars_left'] <= 0:
                del self._pending_retest[symbol]

        # ----- Path B: register a new pending retest on a fresh direct break -----
        # Skip if Path A fired (Path A supersedes), if already pending, or if currently in squeeze
        # (a break inside squeeze is not yet a confirmed release).
        direct_break = (
            (not squeeze_now)
            and (not was_squeeze)
            and price > ub * (1 + self.break_buffer)
        )
        if direct_break and (symbol not in self._pending_retest) and (not path_a) and (not path_b):
            self._pending_retest[symbol] = {'price': ub, 'bars_left': self.retest_window}
            return None

        if not (path_a or path_b):
            return None

        # Path A supersedes any lingering pending retest for this symbol.
        if path_a and symbol in self._pending_retest:
            del self._pending_retest[symbol]

        # ----- Confirmation gates (apply to both paths) -----
        vr = ind.volume_ratio(v, 20)
        if vr < self.vol_mult:
            return None
        adx, _, _ = ind.calculate_adx(h, l, c, 14)
        if adx < self.adx_min:
            return None
        adx_slp = ind.adx_slope(h, l, c, period=14, lookback=3)
        if adx_slp <= 0:
            return None

        # ----- Sizing -----
        atr = ind.current_atr(h, l, c, 14)
        tp = price + atr * self.tp_mult
        sl = price - atr * self.sl_mult
        tp1 = price + atr * self.tp_mult * 0.5  # partial-exit at half-TP distance

        # ----- Strength scoring -----
        # Base 0.50 matches the Hard Math Floor minimum (Phase-2 gate). Bonuses stack on top:
        #   adx_component in [0, 0.40]   -> rewards strong trend regime
        #   vol_bonus in {0.0, 0.10, 0.20} -> tiered reward for volume spikes
        adx_component = min(0.40, max(0.0, (adx - 20) / 50))
        vol_bonus = 0.20 if vr >= 3.0 else (0.10 if vr >= 2.0 else 0.0)
        strength = min(1.0, 0.50 + adx_component + vol_bonus)

        path_label = 'squeeze_release' if path_a else 'retest'
        sig = Signal(
            self._name, symbol, SignalDirection.LONG, strength,
            price, sl, tp, tp1, 0.5,
            {
                'adx': adx,
                'adx_slope': adx_slp,
                'path': path_label,
                'squeeze_bars_prior': squeeze_bars_prior if path_a else 0,
                'vol_ratio': vr,
            },
        )
        self._record_signal(sig)
        return sig
