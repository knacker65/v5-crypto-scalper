import logging
from typing import Optional, Any
import pandas as pd
from strategy_base import BaseStrategy, Signal, SignalDirection
import indicators as ind

logger = logging.getLogger("V4Strategy.MR")


class MeanReversionStrategy(BaseStrategy):
    """Mean-reversion longs only in genuinely reversion-friendly regimes.

    Three additions over V4.4d:
      1. VWAP-distance score: price must be >= vwap_distance_min * ATR below VWAP.
         Catches genuine dislocations, not gradual drift.
      2. StochRSI bullish divergence: price prints a lower low while StochRSI K
         prints a higher low — evidence selling is exhausting.
      3. Hard regime gate: if ADX > 30 AND ema_alignment == -1 (strong down-trend),
         refuse to trade. Prevents the classic "catching a falling knife" failure.
    """

    def __init__(
        self,
        enabled: bool = True,
        weight: float = 1.0,
        rsi_period: int = 14,
        bb_period: int = 20,
        bb_std: float = 1.8,
        vwap_lookback: int = 50,
        vwap_distance_min: float = 0.8,
        stoch_max: float = 20.0,
        adx_falling_knife: float = 30.0,
        divergence_lookback: int = 10,
        require_divergence: bool = False,
        **kwargs: Any,
    ):
        super().__init__("MeanReversion", enabled, weight)
        self.rsi_period = rsi_period
        self.bb_period = bb_period
        self.bb_std = bb_std
        self.vwap_lb = vwap_lookback
        self.vwap_dist_min = vwap_distance_min
        self.stoch_max = stoch_max
        self.adx_fk = adx_falling_knife
        self.div_lb = divergence_lookback
        self.require_divergence = require_divergence

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Optional[Signal]:
        if not self._enabled or not self._validate_dataframe(df):
            return None
        c, h, l, v = df['close'], df['high'], df['low'], df['volume']
        price = float(c.iloc[-1])

        rsi = ind.calculate_rsi(c, self.rsi_period)
        if rsi is None:
            return None

        # --- Hard regime gate (falling knife protection) ---
        adx, _, _ = ind.calculate_adx(h, l, c, 14)
        ema_align = ind.ema_alignment(c, 9, 21)
        if adx > self.adx_fk and ema_align == -1:
            return None

        # --- Adaptive RSI threshold by volatility regime ---
        _, vol_pct = ind.atr_percentile(h, l, c, 14, 100)
        thresh = 38 if vol_pct > 75 else (28 if vol_pct < 25 else 32)
        if rsi >= thresh:
            return None

        # --- BB lower-band touch ---
        _, _, lower = ind.bollinger_bands(c, self.bb_period, self.bb_std)
        if price >= lower.iloc[-1]:
            return None

        # --- StochRSI deep-oversold confirmation ---
        k_series, _ = ind.stoch_rsi_series(c, self.rsi_period)
        if pd.isna(k_series.iloc[-1]) or float(k_series.iloc[-1]) > self.stoch_max:
            return None

        # --- VWAP-distance score: how many ATRs below VWAP is price? ---
        atr = ind.current_atr(h, l, c, 14)
        vwap_val = ind.vwap(h, l, c, v, self.vwap_lb)
        vwap_dist = ind.vwap_distance_score(c, vwap_val, atr)
        if vwap_dist < self.vwap_dist_min:
            return None

        # --- Optional: require explicit bullish divergence on StochRSI ---
        # Divergence is a strong tell but reduces signal count significantly.
        # On by default in trending regimes (adx > 20), off in pure ranges.
        has_div = ind.bullish_divergence(c, k_series, lookback=self.div_lb)
        if self.require_divergence and not has_div:
            return None
        if adx > 20 and not has_div:
            # Soft requirement: in mid-strength regimes require divergence to fire.
            return None

        # --- Sizing ---
        tp = price + atr * 2.5
        sl = price - atr * 1.5
        tp1 = price * 1.003

        # Strength: base 0.55, scaled by (a) how deep below threshold the RSI is,
        # (b) the VWAP-distance score, (c) divergence bonus.
        rsi_depth = max(0.0, min(1.0, (thresh - rsi) / max(1.0, thresh)))
        vwap_score_norm = max(0.0, min(1.0, (vwap_dist - self.vwap_dist_min) / 1.5))
        strength = 0.55 + 0.20 * rsi_depth + 0.15 * vwap_score_norm + (0.10 if has_div else 0.0)
        strength = min(1.0, strength)

        sig = Signal(
            self._name, symbol, SignalDirection.LONG, strength,
            price, sl, tp, tp1, 0.5,
            {
                'rsi': rsi,
                'vol_pct': vol_pct,
                'adx': adx,
                'ema_align': ema_align,
                'vwap_distance_atr': round(vwap_dist, 3),
                'stoch_k': float(k_series.iloc[-1]),
                'has_divergence': has_div,
            },
        )
        self._record_signal(sig)
        return sig
