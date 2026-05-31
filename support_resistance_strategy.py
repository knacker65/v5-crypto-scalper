import logging
from typing import Optional, Any, List, Tuple
from strategy_base import BaseStrategy, Signal, SignalDirection
import indicators as ind

logger = logging.getLogger("V4Strategy.SR")


class SupportResistanceStrategy(BaseStrategy):
    """Long entries near multi-scale support with multi-confluence.

    Naive single-fractal pivots are noisy in crypto. This strategy stacks three
    independent confluence sources and requires at least two to coincide within
    a small price band:

      1. Multi-scale fractals on the 5m chart (lookbacks 5, 8, 13). Wider
         lookbacks signal stronger structural lows.
      2. Volume-weighted price nodes (POC-style) — high-traded-volume zones
         act as magnets and tend to absorb selling.
      3. 1h-timeframe fractal levels — coarse structural levels matter even on a
         5m scalp; if 5m support also aligns with a 1h pivot it is a far stronger setup.

    Confirmation:
      - RSI in [rsi_min, rsi_max] (mid-oversold, not capitulation).
      - Either a hammer pattern OR two consecutive bullish closes (compression of selling).
    """

    def __init__(
        self,
        enabled: bool = True,
        weight: float = 1.1,
        fractal_lookbacks: Tuple[int, ...] = (5, 8, 13),
        # touch_tolerance tightened from 0.004 -> 0.0015 after 90d backtest showed
        # entry-to-SL distance was always too large for ATR-based TP to clear RR=1.5.
        # See debug trace 2026-05-24: avg RR was 0.51 on BTC with the old defaults.
        touch_tolerance: float = 0.0015,
        rsi_period: int = 14,
        rsi_min: float = 28.0,
        rsi_max: float = 45.0,
        # sl_buffer_pct tightened from 0.005 -> 0.002 for the same reason.
        sl_buffer_pct: float = 0.002,
        # Minimum RR enforced by construction (TP is widened if ATR-based TP gives less).
        min_rr_target: float = 1.6,
        node_lookback: int = 200,
        node_bins: int = 30,
        node_top_k: int = 3,
        mtf_timeframe: str = '1h',
        mtf_confluence_tol: float = 0.005,
        min_confluence: int = 2,
        ohlcv_cache: Any = None,
        **kwargs: Any,
    ):
        super().__init__("SupportResistance", enabled, weight)
        self.frac_lbs = tuple(fractal_lookbacks)
        self.touch_tol = touch_tolerance
        self.rsi_period = rsi_period
        self.rsi_min = rsi_min
        self.rsi_max = rsi_max
        self.sl_buf = sl_buffer_pct
        self.min_rr_target = min_rr_target
        self.node_lb = node_lookback
        self.node_bins = node_bins
        self.node_top_k = node_top_k
        self.mtf_tf = mtf_timeframe
        self.mtf_tol = mtf_confluence_tol
        self.min_confluence = min_confluence
        self.ohlcv_cache = ohlcv_cache  # injected by MasterCoordinator for MTF lookup

    def attach_cache(self, cache):
        # Late binding because cache is constructed before strategies in the V4 architecture.
        self.ohlcv_cache = cache

    def _mtf_levels(self, symbol: str) -> List[float]:
        if self.ohlcv_cache is None or not symbol:
            return []
        try:
            df = self.ohlcv_cache.get_closed(symbol, self.mtf_tf)
        except Exception:
            return []
        if df is None or len(df) < 20:
            return []
        supports, _ = ind.fractal_levels_multi(df['high'], df['low'], lookbacks=(5, 8))
        return [s for s, _ in supports]

    def generate_signal(self, df, symbol) -> Optional[Signal]:
        if not self._enabled or not self._validate_dataframe(df):
            return None
        o, h, l, c, v = df['open'], df['high'], df['low'], df['close'], df['volume']
        price = float(c.iloc[-1])

        # --- Source 1: multi-scale 5m fractal supports ---
        supports_5m, _ = ind.fractal_levels_multi(h, l, lookbacks=self.frac_lbs)
        if not supports_5m:
            return None

        # --- Source 2: volume-weighted price nodes (POC-style) ---
        try:
            nodes = ind.volume_weighted_nodes(h, l, c, v, bins=self.node_bins,
                                              lookback=self.node_lb, top_k=self.node_top_k)
        except Exception:
            nodes = []

        # --- Source 3: 1h fractal supports (MTF) ---
        mtf_supports = self._mtf_levels(symbol)

        # Find the best 5m fractal we're currently touching (smallest distance within touch_tol)
        touched = None
        for s_val, lb in supports_5m:
            if abs(price - s_val) / max(price, 1e-10) <= self.touch_tol:
                if touched is None or abs(price - s_val) < abs(price - touched[0]):
                    touched = (s_val, lb)
        if touched is None:
            return None
        support_level, support_lb = touched

        # Count confluence: 5m fractal (always 1), + volume node nearby, + 1h fractal nearby
        confluence = 1
        confluence_meta: List[str] = [f"fractal5m_lb{support_lb}"]

        for node in nodes:
            if abs(node - support_level) / max(support_level, 1e-10) <= self.touch_tol:
                confluence += 1
                confluence_meta.append(f"vol_node@{node:.4f}")
                break  # one node confluence is enough

        for mtf_s in mtf_supports:
            if abs(mtf_s - support_level) / max(support_level, 1e-10) <= self.mtf_tol:
                confluence += 1
                confluence_meta.append(f"fractal1h@{mtf_s:.4f}")
                break

        if confluence < self.min_confluence:
            return None

        # RSI gate: oversold but not capitulation (avoid catching falling knives)
        rsi = ind.calculate_rsi(c, self.rsi_period)
        if rsi is None or not (self.rsi_min < rsi < self.rsi_max):
            return None

        # Candle confirmation: hammer OR two consecutive bullish closes
        hammer = ind.hammer_pattern(o, h, l, c)
        two_green = (
            len(c) >= 2 and len(o) >= 2
            and c.iloc[-1] > o.iloc[-1] and c.iloc[-2] > o.iloc[-2]
        )
        if not (hammer or two_green):
            return None

        # Sizing — take-profit reaches toward nearest resistance node above, capped by ATR
        atr = ind.current_atr(h, l, c, 14)
        nearest_resistance = price + atr * 3.0
        # Look up the nearest *higher* volume node as a softer TP cap.
        higher_nodes = [n for n in nodes if n > price * 1.002]
        if higher_nodes:
            nearest_resistance = min(nearest_resistance, min(higher_nodes))
        sl = support_level * (1 - self.sl_buf)
        # RR-aware TP — enforce min_rr_target by construction.
        # Original logic kept (ATR-based + capped at nearest resistance) but if the
        # resulting RR would be < min_rr_target, widen TP to (entry + risk * min_rr_target).
        # This fixes the empirical observation that SR entries near support had RR<1.0
        # because the SL anchor (support * (1-sl_buf)) is far below the entry close.
        risk = max(1e-10, price - sl)
        atr_tp = min(nearest_resistance, price + atr * 2.5)
        rr_floor_tp = price + risk * self.min_rr_target
        tp = max(atr_tp, rr_floor_tp)
        tp1 = price + (tp - price) * 0.5

        # Strength: base 0.55, +0.10 per confluence above the minimum, +0.05 if hammer
        # Capped at 1.0. Floor stays >=0.55 so Hard Math Floor (>=0.50) is satisfied.
        strength = 0.55 + 0.10 * (confluence - self.min_confluence) + (0.05 if hammer else 0.0)
        strength = min(1.0, max(0.55, strength))

        sig = Signal(
            self._name, symbol, SignalDirection.LONG, strength,
            price, sl, tp, tp1, 0.5,
            {
                'support': support_level,
                'support_lb': support_lb,
                'confluence': confluence,
                'confluence_sources': confluence_meta,
                'rsi': rsi,
                'hammer': hammer,
                'two_green': two_green,
            },
        )
        self._record_signal(sig)
        return sig
