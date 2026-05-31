import threading, logging
from typing import Dict, Optional, Tuple, Set, Callable
from dataclasses import dataclass, field

logger = logging.getLogger("V4CapitalAllocator")

@dataclass
class StrategyBudget:
    name: str
    target_fraction: float
    committed_usdt: float = 0.0
    locked_symbols: Set[str] = field(default_factory=set)
    total_requests: int = 0
    granted_requests: int = 0
    denied_requests: int = 0

class CapitalAllocator:
    def __init__(self, strategy_budgets: Dict[str, float], get_total_pool_fn: Callable[[], float], max_concurrent_positions=5, max_strategy_overshoot=1.20):
        total = sum(strategy_budgets.values())
        if total > 1.0: strategy_budgets = {k: v/total for k, v in strategy_budgets.items()}
        self.budgets = {n: StrategyBudget(name=n, target_fraction=f) for n, f in strategy_budgets.items()}
        self.get_total_pool = get_total_pool_fn
        self.max_concurrent_positions = max_concurrent_positions
        self.max_strategy_overshoot = max_strategy_overshoot
        self.symbol_owners: Dict[str, str] = {}
        self._global_gate: Optional[Callable] = None
        self._lock = threading.RLock()

    def set_global_gate(self, gate):
        with self._lock: self._global_gate = gate

    def try_lock_symbol(self, strategy, symbol):
        with self._lock:
            owner = self.symbol_owners.get(symbol)
            if owner is None:
                self.symbol_owners[symbol] = strategy
                self.budgets.get(strategy).locked_symbols.add(symbol)
                return True
            return owner == strategy

    def release_symbol(self, strategy, symbol):
        with self._lock:
            if self.symbol_owners.get(symbol) == strategy:
                del self.symbol_owners[symbol]
                self.budgets.get(strategy).locked_symbols.discard(symbol)

    def request_capital(self, strategy, symbol, desired_usdt):
        with self._lock:
            budget = self.budgets.get(strategy)
            if not budget: return 0.0, "unknown_strategy"
            budget.total_requests += 1
            if self._global_gate:
                allowed, reason = self._global_gate(strategy, symbol)
                if not allowed:
                    budget.denied_requests += 1
                    return 0.0, f"gate:{reason}"
            owner = self.symbol_owners.get(symbol)
            if owner and owner != strategy:
                budget.denied_requests += 1
                return 0.0, f"locked:{owner}"
            if not owner and len(self.symbol_owners) >= self.max_concurrent_positions:
                budget.denied_requests += 1
                return 0.0, "max_concurrent"
            pool = max(0.0, self.get_total_pool())
            ceiling = budget.target_fraction * pool * self.max_strategy_overshoot
            remaining = max(0.0, ceiling - budget.committed_usdt)
            granted = min(desired_usdt, remaining)
            if granted < 50.0:
                budget.denied_requests += 1
                return 0.0, "insufficient_budget"
            if not owner:
                self.symbol_owners[symbol] = strategy
                budget.locked_symbols.add(symbol)
            budget.committed_usdt += granted
            budget.granted_requests += 1
            return granted, "ok"

    def release_capital(self, strategy, symbol, release_usdt, unlock_symbol=False):
        with self._lock:
            budget = self.budgets.get(strategy)
            if not budget: return
            budget.committed_usdt = max(0.0, budget.committed_usdt - release_usdt)
            if unlock_symbol: self.release_symbol(strategy, symbol)

    def get_allocation_report(self):
        with self._lock:
            pool = self.get_total_pool()
            return {
                'total_pool': round(pool, 2),
                'total_committed': round(sum(b.committed_usdt for b in self.budgets.values()), 2),
                'open_positions': len(self.symbol_owners),
                'max_positions': self.max_concurrent_positions,
                'strategies': {n: {'target_pct': b.target_fraction*100, 'committed_usdt': b.committed_usdt, 'requests': b.total_requests, 'denied': b.denied_requests} for n, b in self.budgets.items()},
                'symbol_owners': dict(self.symbol_owners)
            }