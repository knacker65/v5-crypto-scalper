import logging
from typing import Optional, Any
import pandas as pd
from strategy_base import BaseStrategy, Signal, SignalDirection
import indicators as ind

logger = logging.getLogger("V4Strategy.Momentum")


class MomentumStrategy(BaseStrategy):
    """Trend continuation longs with three exhaustion / false-start filters.

    Additions over V4.4d:
      1. MACD-histogram acceleration: require h''(t) > 0 — momentum still expanding.
         Blocks late-cycle entries where MACD histogram is positive but flattening.
      2. Volume ignition: require last-bar volume >= ignition_mult * EWM-decayed
         volume (halflife 10). Catches the sharp surge that marks a real impulse;
         filters out slow drift moves.
      3. Exhaustion block: if RSI >= rsi_exhaustion AND bearish divergence is
         present on the last `divergence_lookback` bars, reject. Stops the bot
         from buying parabolic blow-off tops.
    """

    def __init__(
        self,
        enabled: bool = True,
        weight: float = 1.2,
        rsi_period: int = 14,
        rsi_min: float = 55.0,
        rsi_max: float = 72.0,
        ema_fast: int = 9,
        ema_slow: int = 21,
        volume_multiplier: float = 1.3,
        tp_atr_mult: float = 3.0,
        sl_atr_mult: float = 1.5,
        ignition_mult: float = 1.8,
        ignition_halflife: int = 10,
        rsi_exhaustion: float = 70.0,
        divergence_lookback: int = 10,
        **kwargs: Any,
    ):
        super().__init__("Momentum", enabled, weight)
        self.rsi_period = rsi_period
        self.rsi_min = rsi_min
        self.rsi_max = rsi_max
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.vol_mult = volume_multiplier
        self.tp_mult = tp_atr_mult
        self.sl_mult = sl_atr_mult
        self.ignition_mult = ignition_mult
        self.ignition_hl = ignition_halflife
        self.rsi_exhaustion = rsi_exhaustion
        self.div_lb = divergence_lookback

    def generate_signal(self, df, symbol) -> Optional[Signal]:
        if not self._enabled or not self._validate_dataframe(df):
            return None
        c, h, l, v = df['close'], df['high'], df['low'], df['volume']
        price = float(c.iloc[-1])

        rsi = ind.calculate_rsi(c, self.rsi_period)
        if rsi is None or not (self.rsi_min < rsi < self.rsi_max):
            return None

        # --- EMA alignment + slope ---
        ef = ind.ema(c, self.ema_fast).iloc[-1]
        es = ind.ema(c, self.ema_slow).iloc[-1]
        es_prev = ind.ema(c, self.ema_slow).iloc[-2]
        if not (ef > es and es > es_prev):
            return None

        # --- MACD histogram + acceleration gate ---
        macd_df = ind.macd(c)
        hist = float(macd_df['histogram'].iloc[-1])
        if hist <= 0:
            return None
        accel = ind.macd_histogram_acceleration(c)
        if accel <= 0:
            return None  # histogram is positive but no longer expanding — momentum stalling

        # --- Volume ignition: sharp surge vs EWM-decayed baseline ---
        ewm_vol = ind.volume_ewm_decay(v, halflife=self.ignition_hl)
        cur_vol = float(v.iloc[-1])
        if cur_vol < self.ignition_mult * ewm_vol:
            return None
        # Maintain the legacy multiplier check too — simple 20-bar mean as a fallback floor.
        if ind.volume_ratio(v, 20) < self.vol_mult:
            return None

        # --- Exhaustion block: reject if overbought + bearish divergence on RSI ---
        rsi_full = ind.rsi_series(c, self.rsi_period)
        if rsi >= self.rsi_exhaustion and ind.bearish_divergence(c, rsi_full, lookback=self.div_lb):
            return None

        # --- Sizing ---
        atr = ind.current_atr(h, l, c, 14)
        tp = price + atr * self.tp_mult
        # Cap downside at the slow EMA (recent dynamic support) when it's tighter than ATR-stop.
        sl = max(price - atr * self.sl_mult, es * 0.995)
        tp1 = price + atr * self.tp_mult * 0.5

        # --- Strength scoring ---
        # base 0.55 + rsi-in-band component + acceleration bonus + volume ignition bonus.
        rsi_band_pos = (rsi - self.rsi_min) / max(1.0, (self.rsi_max - self.rsi_min))
        accel_bonus = 0.10 if accel > 0 else 0.0  # always true here, but keeps room for tuning
        ignition_bonus = 0.10 if cur_vol >= 2.5 * ewm_vol else 0.0
        strength = 0.55 + 0.20 * rsi_band_pos + accel_bonus + ignition_bonus
        strength = min(1.0, max(0.55, strength))

        sig = Signal(
            self._name, symbol, SignalDirection.LONG, strength,
            price, sl, tp, tp1, 0.5,
            {
                'rsi': rsi,
                'macd_hist': hist,
                'macd_accel': accel,
                'vol_ratio_ewm': round(cur_vol / max(1e-10, ewm_vol), 3),
            },
        )
        self._record_signal(sig)
        return sig
