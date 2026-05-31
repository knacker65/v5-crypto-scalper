"""
regime_detector.py - V4 Marktregime-Erkennung
==============================================
Klassifiziert Marktphasen: mean_reversion, trending, high_vol, low_vol.
Nutzt ADX + ATR-Perzentil + EMA-Alignment.

NEU: Regime-Overrides - auch in Trends traden wenn:
  1. RSI tief ueberverkauft (< 22) -> Schnapp-Back-Setup
  2. Trend-Erschoepfung (DI-Linien konvergieren) -> Trend verliert Kraft
"""

from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from enum import Enum
from datetime import datetime

import pandas as pd

import indicators as ind
from config import (
    REGIME_ADX_PERIOD,
    REGIME_ADX_TREND,
    REGIME_ADX_STRONG,
    REGIME_VOL_HIGH,
    REGIME_VOL_LOW,
    REGIME_EMA_FAST,
    REGIME_EMA_MEDIUM,
    REGIME_RSI_OVERRIDE_ENABLED,
    REGIME_RSI_OVERRIDE_THRESHOLD,
    REGIME_TREND_EXHAUSTION_ENABLED,
    REGIME_DI_CONVERGENCE_THRESHOLD,
)


class MarketRegime(Enum):
    MEAN_REVERSION = "mean_reversion"
    TRENDING_UP = "trending_up"
    TRENDING_DOWN = "trending_down"
    HIGH_VOLATILITY = "high_volatility"
    LOW_VOLATILITY = "low_volatility"
    NEUTRAL = "neutral"


@dataclass
class RegimeState:
    regime: MarketRegime
    confidence: float
    adx: float
    volatility_percentile: float
    trend_direction: int
    atr_ratio: float
    bb_width_percentile: float
    timestamp: datetime
    plus_di: float = 0.0
    minus_di: float = 0.0
    adx_slope: float = 0.0


class RegimeDetector:
    """
    V4 Regime-Detektor mit Overrides.

    Faktoren:
      1. ADX(14): Trend-Staerke (>35 = trending)
      2. ATR-Perzentil: Volatilitaets-Kontext
      3. BB-Breite: Squeeze vs Expansion
      4. EMA-Alignment: Trend-Richtung
      5. DI-Konvergenz: Trend-Erschoepfung erkennen
      6. ADX-Slope: Trend beschleunigt oder verlangsamt
    """

    def __init__(
        self,
        adx_period: int = REGIME_ADX_PERIOD,
        adx_trending_threshold: float = REGIME_ADX_TREND,
        adx_strong_trend: float = REGIME_ADX_STRONG,
        atr_lookback: int = 100,
        volatility_high_pct: float = REGIME_VOL_HIGH,
        volatility_low_pct: float = REGIME_VOL_LOW,
        bb_width_lookback: int = 100,
        ema_fast: int = REGIME_EMA_FAST,
        ema_medium: int = REGIME_EMA_MEDIUM,
        momentum_lookback: int = 10,
        momentum_threshold: float = 0.015,
        # Override parameters
        rsi_override_enabled: bool = REGIME_RSI_OVERRIDE_ENABLED,
        rsi_override_threshold: float = REGIME_RSI_OVERRIDE_THRESHOLD,
        trend_exhaustion_enabled: bool = REGIME_TREND_EXHAUSTION_ENABLED,
        di_convergence_threshold: float = REGIME_DI_CONVERGENCE_THRESHOLD,
    ):
        self.adx_period = adx_period
        self.adx_trending = adx_trending_threshold
        self.adx_strong = adx_strong_trend
        self.atr_lookback = atr_lookback
        self.vol_high_pct = volatility_high_pct
        self.vol_low_pct = volatility_low_pct
        self.bb_width_lookback = bb_width_lookback
        self.ema_fast = ema_fast
        self.ema_medium = ema_medium
        self.momentum_lookback = momentum_lookback
        self.momentum_threshold = momentum_threshold

        # Override settings
        self.rsi_override_enabled = rsi_override_enabled
        self.rsi_override_threshold = rsi_override_threshold
        self.trend_exhaustion_enabled = trend_exhaustion_enabled
        self.di_convergence_threshold = di_convergence_threshold

        # History for ADX slope calculation
        self._adx_history: Dict[str, list] = {}

    def detect(self, df: pd.DataFrame, symbol: str = "") -> RegimeState:
        """
        Analysiert OHLCV-Daten und klassifiziert das Marktregime.

        Args:
            df: DataFrame mit columns ['open','high','low','close','volume']
            symbol: Symbol-Name fuer History-Tracking

        Returns:
            RegimeState mit vollstaendiger Klassifikation
        """
        if len(df) < 50:
            return RegimeState(
                regime=MarketRegime.NEUTRAL,
                confidence=0.0,
                adx=20.0,
                volatility_percentile=50.0,
                trend_direction=0,
                atr_ratio=1.0,
                bb_width_percentile=50.0,
                timestamp=datetime.now(),
                plus_di=20.0,
                minus_di=20.0,
                adx_slope=0.0,
            )

        high = df['high']
        low = df['low']
        close = df['close']

        # Alle Faktoren berechnen
        adx, plus_di, minus_di = ind.calculate_adx(high, low, close, self.adx_period)
        atr_pct, vol_percentile = ind.atr_percentile(
            high, low, close, self.adx_period, self.atr_lookback
        )
        bb_width_pct = ind.bb_width_percentile(close, self.bb_width_lookback)
        ema_trend = ind.ema_alignment(close, self.ema_fast, self.ema_medium)

        # Momentum
        if len(close) >= self.momentum_lookback:
            momentum = abs(close.iloc[-1] - close.iloc[-self.momentum_lookback]) / close.iloc[-self.momentum_lookback]
        else:
            momentum = 0.0

        # Trend-Richtung bestimmen
        trend_dir = 0
        if plus_di > minus_di * 1.1:
            trend_dir = 1
        elif minus_di > plus_di * 1.1:
            trend_dir = -1

        # EMA und DI kombinieren
        if ema_trend == trend_dir and trend_dir != 0:
            final_trend = trend_dir
        elif ema_trend != 0:
            final_trend = ema_trend
        else:
            final_trend = trend_dir

        # Regime-Klassifikation
        regime = MarketRegime.NEUTRAL
        confidence = 0.5

        # 1. HIGH VOLATILITY
        if vol_percentile >= self.vol_high_pct:
            regime = MarketRegime.HIGH_VOLATILITY
            confidence = min(1.0, (vol_percentile - self.vol_high_pct) / 15.0 + 0.6)

        # 2. LOW VOLATILITY
        elif vol_percentile <= self.vol_low_pct and bb_width_pct <= 30:
            regime = MarketRegime.LOW_VOLATILITY
            confidence = min(1.0, (self.vol_low_pct - vol_percentile) / 15.0 + 0.6)

        # 3. TRENDING
        elif adx >= self.adx_trending:
            if final_trend > 0:
                regime = MarketRegime.TRENDING_UP
            elif final_trend < 0:
                regime = MarketRegime.TRENDING_DOWN
            else:
                regime = MarketRegime.NEUTRAL
            confidence = min(1.0, (adx - self.adx_trending) / 20.0 + 0.6)

        # 4. MEAN REVERSION
        elif adx < self.adx_trending - 5 and vol_percentile > self.vol_low_pct:
            regime = MarketRegime.MEAN_REVERSION
            mr_score = (self.adx_trending - adx) / self.adx_trending
            vol_score = min(1.0, vol_percentile / 60.0)
            confidence = 0.5 + mr_score * vol_score * 0.4

        # Neutral confidence
        if regime == MarketRegime.NEUTRAL:
            confidence = max(0.3, 1.0 - abs(adx - 20) / 30.0)

        # ATR Ratio
        atr_hist = pd.Series([
            (high.iloc[max(0, i-self.adx_period+1):i+1].max() -
             low.iloc[max(0, i-self.adx_period+1):i+1].min())
            for i in range(len(df) - self.atr_lookback, len(df))
        ])
        atr_median = atr_hist.median() if len(atr_hist) > 0 else 1
        current_range = high.iloc[-self.adx_period:].max() - low.iloc[-self.adx_period:].min()
        atr_ratio = current_range / atr_median if atr_median > 0 else 1.0

        # ADX slope (trend acceleration/deceleration)
        adx_slope = 0.0
        if symbol:
            history = self._adx_history.get(symbol, [])
            history.append(adx)
            history = history[-10:]  # Keep last 10 values
            self._adx_history[symbol] = history
            if len(history) >= 5:
                adx_slope = adx - history[0]  # Change over last 5-10 periods

        return RegimeState(
            regime=regime,
            confidence=round(confidence, 3),
            adx=round(adx, 2),
            volatility_percentile=round(vol_percentile, 1),
            trend_direction=final_trend,
            atr_ratio=round(atr_ratio, 2),
            bb_width_percentile=round(bb_width_pct, 1),
            timestamp=datetime.now(),
            plus_di=round(plus_di, 2),
            minus_di=round(minus_di, 2),
            adx_slope=round(adx_slope, 2),
        )

    def should_trade_mean_reversion(
        self, state: RegimeState, rsi: Optional[float] = None
    ) -> Tuple[bool, str]:
        """
        Bestimmt ob Mean-Reversion-Trading erlaubt ist.

        Args:
            state: Aktueller RegimeState
            rsi: Aktueller RSI-Wert (fuer Override-Checks)

        Returns: (should_trade, reason)
        """
        # --- ALWAYS ALLOW ---
        if state.regime == MarketRegime.MEAN_REVERSION:
            return True, f"MR regime (ADX={state.adx:.1f}, conf={state.confidence:.0%})"

        if state.regime == MarketRegime.NEUTRAL and state.confidence < 0.6:
            return True, f"Neutral regime, low confidence (ADX={state.adx:.1f})"

        if state.regime == MarketRegime.LOW_VOLATILITY:
            return True, f"Low vol - reduced size (vol_pct={state.volatility_percentile:.0f}%)"

        if state.regime == MarketRegime.HIGH_VOLATILITY:
            return True, f"High vol - trade with 50% size (vol_pct={state.volatility_percentile:.0f}%)"

        # --- OVERRIDES FOR TRENDING REGIMES ---
        if state.regime in (MarketRegime.TRENDING_UP, MarketRegime.TRENDING_DOWN):
            reasons = []

            # 1. RSI Deep Oversold Override
            if self.rsi_override_enabled and rsi is not None:
                if rsi < self.rsi_override_threshold:
                    return True, (
                        f"RSI OVERRIDE: RSI={rsi:.1f} < {self.rsi_override_threshold} "
                        f"(ADX={state.adx:.1f}) -> deep oversold snap-back"
                    )

            # 2. Trend Exhaustion Override
            if self.trend_exhaustion_enabled:
                di_diff = abs(state.plus_di - state.minus_di)
                if di_diff < self.di_convergence_threshold:
                    return True, (
                        f"TREND EXHAUSTION: DI+={state.plus_di:.1f} DI-={state.minus_di:.1f} "
                        f"diff={di_diff:.1f} < {self.di_convergence_threshold} -> trend losing strength"
                    )

                # ADX falling = trend decelerating
                if state.adx_slope < -3:
                    return True, (
                        f"ADX FALLING: slope={state.adx_slope:.1f} -> trend decelerating, "
                        f"MR opportunity"
                    )

            # No override triggered -> skip
            trend_emoji = "[UP]" if state.regime == MarketRegime.TRENDING_UP else "[DN]"
            return False, (
                f"{trend_emoji} Strong trend - skip MR (ADX={state.adx:.1f}, "
                f"DI+={state.plus_di:.1f} DI-={state.minus_di:.1f})"
            )

        return False, f"Unknown regime: {state.regime.value}"

    def get_parameter_adjustments(self, state: RegimeState) -> Dict[str, float]:
        """
        Strategie-Parameter-Anpassungen basierend auf Regime.
        Returns: Multiplikatoren- und Adjustments-Dict
        """
        adjustments = {
            'position_size_multiplier': 1.0,
            'profit_target_multiplier': 1.0,
            'stop_loss_multiplier': 1.0,
            'rsi_threshold_adjustment': 0,
            'cooldown_multiplier': 1.0,
        }

        if state.regime == MarketRegime.MEAN_REVERSION:
            adjustments['position_size_multiplier'] = 1.2

        elif state.regime == MarketRegime.TRENDING_UP:
            adjustments['position_size_multiplier'] = 0.5  # Changed: allow small size instead of 0
            adjustments['profit_target_multiplier'] = 1.5
            adjustments['stop_loss_multiplier'] = 1.3
            adjustments['rsi_threshold_adjustment'] = -3  # More lenient RSI

        elif state.regime == MarketRegime.TRENDING_DOWN:
            adjustments['position_size_multiplier'] = 0.5  # Changed: allow small size instead of 0
            adjustments['rsi_threshold_adjustment'] = -5  # Much more lenient RSI
            adjustments['stop_loss_multiplier'] = 1.2

        elif state.regime == MarketRegime.HIGH_VOLATILITY:
            adjustments['position_size_multiplier'] = 0.5
            adjustments['profit_target_multiplier'] = 1.5
            adjustments['stop_loss_multiplier'] = 1.5
            adjustments['rsi_threshold_adjustment'] = -5
            adjustments['cooldown_multiplier'] = 2.0

        elif state.regime == MarketRegime.LOW_VOLATILITY:
            adjustments['position_size_multiplier'] = 0.7
            adjustments['profit_target_multiplier'] = 0.7
            adjustments['stop_loss_multiplier'] = 0.8
            adjustments['rsi_threshold_adjustment'] = 3

        return adjustments
