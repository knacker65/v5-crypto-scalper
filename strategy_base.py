from typing import Dict, Optional, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import logging, pandas as pd, numpy as np

logger = logging.getLogger("V4Strategies")

class SignalDirection(Enum):
    LONG = "long"; SHORT = "short"; NEUTRAL = "neutral"

@dataclass
class Signal:
    strategy_name: str; symbol: str; direction: SignalDirection; strength: float
    entry_price: float; stop_loss: float; take_profit: float
    tp1_price: Optional[float] = None; tp1_size_fraction: float = 0.5
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.now)
    
    def risk_reward_ratio(self):
        risk = abs(self.entry_price - self.stop_loss)
        reward = abs(self.take_profit - self.entry_price)
        return reward / risk if risk > 0 else 0.0

class BaseStrategy:
    def __init__(self, name, enabled=True, weight=1.0):
        self._name = name; self._enabled = enabled; self._weight = weight; self._signal_count = 0
        
    def generate_signal(self, df, symbol) -> Optional[Signal]: raise NotImplementedError
    def get_name(self): return self._name
    def get_weight(self): return self._weight
    def is_enabled(self): return self._enabled
    def toggle(self): self._enabled = not self._enabled; return self._enabled
    def _validate_dataframe(self, df, min_rows=50): return df is not None and len(df) >= min_rows and 'close' in df.columns
    def _record_signal(self, signal): self._signal_count += 1

class StrategyRegistry:
    _strategies = {}
    @classmethod
    def register(cls, name, clazz): cls._strategies[name] = clazz
    @classmethod
    def create(cls, name, **kwargs):
        c = cls._strategies.get(name)
        return c(**kwargs) if c else None