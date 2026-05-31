"""
multi_symbol_rotator.py - V4 Dynamische Kapitalallokation
===========================================================
Allokiert Trading-Kapital dynamisch ueber bis zu 10 Symbole.
Basis: ATR-Prozentrang (keine komplexen Schaetzungen).
"""

from typing import Dict, List, Optional
from dataclasses import dataclass
from datetime import datetime, timedelta
import threading
import logging

import pandas as pd
import numpy as np

import indicators as ind

logger = logging.getLogger("V4Rotator")
from config import (
    ROTATOR_MIN_ALLOC,
    ROTATOR_MAX_ALLOC,
    ROTATOR_REBALANCE_MINUTES,
    ROTATOR_VOL_WEIGHT,
    ROTATOR_MR_WEIGHT,
    ROTATOR_TREND_WEIGHT,
)


@dataclass
class SymbolScore:
    symbol: str
    volatility_score: float      # 0-1
    mean_reversion_score: float  # 0-1
    trend_penalty: float         # 0-1 (1 = kein Penalty)
    composite_score: float
    atr_pct: float
    last_updated: datetime


class MultiSymbolRotator:
    """
    V4 Multi-Symbol Rotator.

    Allokations-Logik:
      1. Volatilitaets-Score: Hoehere Volatilitaet = hoehere Allokation
      2. Mean-Reversion-Score: Symbole mit MR-Verhalten bevorzugt
      3. Trend-Penalty: Starke Trends (ADX > 30) reduzieren Allokation
      4. Softmax-Normalisierung + min/max Caps
    """

    def __init__(
        self,
        symbols: List[str],
        volatility_lookback: int = 100,
        mr_lookback: int = 50,
        min_allocation: float = ROTATOR_MIN_ALLOC,
        max_allocation: float = ROTATOR_MAX_ALLOC,
        volatility_weight: float = ROTATOR_VOL_WEIGHT,
        mr_weight: float = ROTATOR_MR_WEIGHT,
        trend_penalty_weight: float = ROTATOR_TREND_WEIGHT,
        rebalance_interval_minutes: int = ROTATOR_REBALANCE_MINUTES,
    ):
        self.symbols = symbols
        self.volatility_lookback = volatility_lookback
        self.mr_lookback = mr_lookback
        self.min_allocation = min_allocation
        self.max_allocation = max_allocation
        self.volatility_weight = volatility_weight
        self.mr_weight = mr_weight
        self.trend_penalty_weight = trend_penalty_weight
        self.rebalance_interval = timedelta(minutes=rebalance_interval_minutes)

        self.symbol_scores: Dict[str, SymbolScore] = {}
        self.allocations: Dict[str, float] = {
            s: 1.0 / len(symbols) for s in symbols
        }
        self.last_rebalance: Optional[datetime] = None
        self.price_history: Dict[str, pd.DataFrame] = {
            s: pd.DataFrame() for s in symbols
        }
        self._lock = threading.Lock()

    def update_price_data(self, symbol: str, ohlcv_df: pd.DataFrame) -> None:
        """Aktualisiert Preis-History fuer ein Symbol."""
        with self._lock:
            if symbol not in self.price_history:
                self.price_history[symbol] = pd.DataFrame()

            self.price_history[symbol] = pd.concat([
                self.price_history[symbol],
                ohlcv_df
            ]).tail(max(self.volatility_lookback, self.mr_lookback) + 50)

            # Duplikate entfernen
            self.price_history[symbol] = self.price_history[
                symbol
            ][~self.price_history[symbol].index.duplicated(keep='last')]

    def _calculate_volatility_score(self, symbol: str) -> float:
        """Volatilitaets-Score basierend auf ATR-Prozentrang."""
        df = self.price_history.get(symbol)
        if df is None or len(df) < self.volatility_lookback:
            return 0.5

        _, vol_pct = ind.atr_percentile(
            df['high'], df['low'], df['close'], 14, self.volatility_lookback
        )
        # Normalisieren: 50th percentile = 0.5, hoeher = volatiler
        return float(np.clip(vol_pct / 100.0, 0.0, 1.0))

    def _calculate_mean_reversion_score(self, symbol: str) -> float:
        """Mean-Reversion-Score basierend auf BB-Oszillation."""
        df = self.price_history.get(symbol)
        if df is None or len(df) < self.mr_lookback:
            return 0.5

        return ind.mean_reversion_score(df['close'], self.mr_lookback)

    def _calculate_trend_penalty(self, symbol: str) -> float:
        """
        Trend-Penalty basierend auf ADX.
        Returns: 1.0 (kein Trend) -> 0.2 (starker Trend)
        """
        df = self.price_history.get(symbol)
        if df is None or len(df) < 28:
            return 1.0

        high = df['high'].iloc[-28:]
        low = df['low'].iloc[-28:]
        close = df['close'].iloc[-28:]

        adx, _, _ = ind.calculate_adx(high, low, close, 14)

        if adx < 15:
            return 1.0
        elif adx > 40:
            return 0.2
        else:
            return 1.0 - (adx - 15) / 25.0 * 0.8

    def calculate_allocations(self, force: bool = False) -> Dict[str, float]:
        """
        Berechnet Kapital-Allokationen ueber alle Symbole.
        Returns: {symbol: allocation_fraction} summiert zu 1.0
        """
        now = datetime.now()

        with self._lock:
            if (not force and self.last_rebalance and
                    now - self.last_rebalance < self.rebalance_interval):
                return self.allocations.copy()

            scores = {}
            raw_scores = {}

            for symbol in self.symbols:
                vol_score = self._calculate_volatility_score(symbol)
                mr_score = self._calculate_mean_reversion_score(symbol)
                trend_penalty = self._calculate_trend_penalty(symbol)

                # Composite Score
                composite = (
                    vol_score * self.volatility_weight +
                    mr_score * self.mr_weight
                ) * trend_penalty

                raw_scores[symbol] = {
                    'volatility': vol_score,
                    'mean_reversion': mr_score,
                    'trend_penalty': trend_penalty,
                    'composite': composite,
                }
                scores[symbol] = composite

            # Softmax fuer glatte Verteilung
            score_values = np.array(list(scores.values()))
            temperature = 1.5
            # Stabilisierter Softmax
            max_score = np.max(score_values)
            exp_scores = np.exp((score_values - max_score) * temperature)
            allocations_raw = exp_scores / exp_scores.sum()

            new_allocations = {}
            for i, symbol in enumerate(self.symbols):
                alloc = allocations_raw[i]
                alloc = max(self.min_allocation, min(self.max_allocation, alloc))
                new_allocations[symbol] = alloc

            # Renormalisieren auf Summe 1.0
            total = sum(new_allocations.values())
            new_allocations = {k: v / total for k, v in new_allocations.items()}

            self.allocations = new_allocations
            self.last_rebalance = now

            # Logging (use logger instead of print for Windows compatibility)
            for symbol in self.symbols:
                rs = raw_scores[symbol]
                logger.info(
                    "[ROTATOR] %s: vol=%.2f mr=%.2f trend_pen=%.2f -> alloc=%.1f%%",
                    symbol, rs['volatility'], rs['mean_reversion'],
                    rs['trend_penalty'], new_allocations[symbol] * 100
                )

            return new_allocations.copy()

    def get_position_size_multiplier(self, symbol: str) -> float:
        """
        Position-Size-Multiplikator fuer ein Symbol.
        Basis-Size * Multiplier = Adjusted Size.
        """
        with self._lock:
            alloc = self.allocations.get(symbol, 1.0 / len(self.symbols))
        n = len(self.symbols)
        return alloc * n

    def get_trade_priority_ranking(self) -> List[str]:
        """Symbole nach Allokation sortiert (hoechste zuerst)."""
        with self._lock:
            return sorted(
                self.allocations.keys(),
                key=lambda s: self.allocations[s],
                reverse=True
            )

    def get_symbol_scores(self) -> Dict[str, dict]:
        """Aktuelle Scores fuer alle Symbole (fuer GUI/Reports)."""
        with self._lock:
            return {
                sym: {
                    'allocation': self.allocations.get(sym, 0),
                    'vol_score': self._calculate_volatility_score(sym),
                    'mr_score': self._calculate_mean_reversion_score(sym),
                    'trend_penalty': self._calculate_trend_penalty(sym),
                }
                for sym in self.symbols
            }
