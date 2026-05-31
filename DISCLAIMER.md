# Disclaimer

**This software is research and educational material. It is NOT financial advice.**

## What the backtests showed

The included trading strategies have been rigorously backtested across:
- 4 timeframes (5m / 1h / 4h / 1d)
- 7 distinct strategies (4 V5 + 3 V6)
- 30+ parameter combinations
- Walk-forward out-of-sample evaluation
- AI meta-labeling with proper data leakage prevention

**The technical strategies bundled with this repository do NOT generate positive expected value on Binance spot majors at retail fees in the 2024-2026 window.** See the "Research findings" section of [README.md](README.md) for the full result matrix.

The only spot-legal configuration found to have walk-forward positive edge was the V6 PairsRotation strategy on the daily timeframe, with an expected annual return of approximately +0.3% on $10,000 of capital — significantly below the operational risk and effort of running an automated trading system.

## Risks of running this software

Running this bot with real capital may result in **total loss of funds**, including but not limited to:

1. **Strategy drawdown** — even with the included risk management (Bayesian Kelly, drawdown circuit breakers, correlation gates), no backtested strategy is guaranteed to be profitable forward.
2. **Software bugs** — despite the integration shakedown test and walk-forward validation, residual bugs may cause unintended trades, missed stops, or position desync.
3. **Exchange risk** — Binance is a centralized exchange. Account freezes, withdrawal halts, or platform failure are possible.
4. **API key exposure** — never commit your `.env` file. Never use API keys with withdrawal permissions for this bot.
5. **Slippage and fees** — the backtest assumes maker fills on entry and taker on exit, with no slippage. Real-world slippage may eat 0.05–0.15% per trade beyond the modeled fees.
6. **Regime change** — strategies that worked historically may stop working as market microstructure evolves.

## Regulatory note (EU / Germany)

Under MiFID II and MiCAR, retail access to crypto perpetual futures in Germany is restricted. The `backtest_perps.py` simulator is included for **research purposes only** — to test the theoretical ceiling of strategy performance if perps were available. **Do not use a VPS to evade these regulations**; doing so may violate exchange Terms of Service and applicable financial law in your jurisdiction.

The spot-trading code paths in this repository are legal in Germany when used with licensed exchanges (Binance, Kraken, Coinbase, Bitvavo, etc.). Always consult a tax advisor regarding capital-gains treatment of automated trading.

## Recommended deployment path

If you choose to use this software despite the findings above:

1. **Reproduce the research** — run the backtests yourself to confirm the findings on current data.
2. **Build new alpha** — the architecture is the gift; the bundled strategies are the cautionary tale.
3. **Paper-trade for at least 30 days** before considering testnet.
4. **Testnet for at least 30 days** before considering live.
5. **Start live with a position size you can afford to lose entirely.**
6. **Use API keys without withdrawal permissions.**
7. **Monitor the four tripwires** (shadow ratio, AI latency, feature drift, allocator drift) continuously.
8. **Never run unsupervised for more than 24 hours** without checking state via `/status` on Telegram.

## No warranty

This software is provided "AS IS" under the [MIT License](LICENSE), without warranty of any kind. The authors and contributors are not liable for any damages, losses, or claims arising from use of this software.

If any part of the above is unclear or you are unsure whether your intended use is appropriate, do not run this software with real capital.
