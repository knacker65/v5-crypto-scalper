"""Fee schedule for Binance spot — V5.0.

Binance spot standard fees: 0.10% taker / 0.10% maker. With BNB-25% discount or
VIP tiering the effective maker can drop to ~0.075%. We model the live-bot rate
slightly under standard maker (0.08%) since the bot uses post-only entries that
qualify for the lower-tier rebate. Taker stays at 0.10% as worst case.
"""
from typing import Tuple

TAKER_FEE_RATE = 0.0010   # 0.10% — market fill or post-only that crossed the book
MAKER_FEE_RATE = 0.0008   # 0.08% — post-only resting fill (Binance VIP/BNB-discount blended)
PAPER_FEE_RATE = TAKER_FEE_RATE  # paper-trade defaults to taker (conservative)

ROUND_TRIP_FEE = TAKER_FEE_RATE * 2
DEFAULT_SLIPPAGE_PCT = 0.0005
SPREAD_PENALTY = 0.00015


def effective_fee(fill_type: str = "taker") -> float:
    """Return the effective per-side fee rate for a fill tagged 'maker' / 'taker' / 'paper'."""
    if fill_type == "maker":
        return MAKER_FEE_RATE
    if fill_type == "paper":
        return PAPER_FEE_RATE
    return TAKER_FEE_RATE


def round_trip_cost_pct(slippage_pct: float = DEFAULT_SLIPPAGE_PCT, fill_type: str = "taker") -> float:
    """Estimated total cost of round-tripping a position as a fraction of notional."""
    fee = effective_fee(fill_type)
    return 2 * fee + 2 * slippage_pct + SPREAD_PENALTY


def fee_on_trade(notional_usdt: float, side: str = "taker") -> float:
    return abs(notional_usdt) * effective_fee(side)


def net_pnl_usdt(
    entry_price: float,
    exit_price: float,
    amount: float,
    entry_fee_rate: float = TAKER_FEE_RATE,
    exit_fee_rate: float = TAKER_FEE_RATE,
) -> Tuple[float, float]:
    """Net PnL in USDT, accounting for separate entry + exit fee rates.

    Proof: gross = (exit - entry) * amount.
           fees = entry_notional * entry_fee + exit_notional * exit_fee + spread_cost.
           net  = gross - fees.
    Calling with the legacy single-rate form is preserved by defaulting both
    rates to TAKER_FEE_RATE.
    """
    gross = (exit_price - entry_price) * amount
    entry_fee = entry_price * amount * entry_fee_rate
    exit_fee = exit_price * amount * exit_fee_rate
    spread_cost = entry_price * amount * SPREAD_PENALTY
    total_fees = entry_fee + exit_fee + spread_cost
    return gross - total_fees, total_fees


def min_tp_pct_for_breakeven(
    fee_rate: float = TAKER_FEE_RATE,
    slippage_pct: float = DEFAULT_SLIPPAGE_PCT,
    safety_margin: float = 0.0002,
) -> float:
    return 2 * fee_rate + 2 * slippage_pct + SPREAD_PENALTY + safety_margin
