# V5.0 — Self-Learning Crypto Scalping Bot

> A production-grade Python trading bot for Binance spot with AI meta-labeling, shadow tracking, and rigorous walk-forward backtesting.
> **Plus: a documented research finding that the included technical strategies don't have positive expected value at retail fees.**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Status: research-complete](https://img.shields.io/badge/status-research--complete-orange.svg)](#research-findings)

---

## TL;DR

This is an evolved-from-V4.4d crypto scalping bot with:
- **Hub-and-spoke architecture** — a `MasterCoordinator` orchestrates 4 parallel `StrategyBot` threads, each running an independent technical strategy.
- **AI meta-labeling** (`AILayer`, `AIGate`) — a `GradientBoostingRegressor` over 22 features predicts expected per-trade PnL and gates signals below a configurable edge floor.
- **Hard Math Floor + Shadow Tracking** — every rejected signal is logged with full features and forward-walked to its hypothetical outcome, so the AI trains on unbiased data instead of only executed trades.
- **Vectorized walk-forward backtest** — replays years of historical OHLCV through the same code paths the live bot uses, with proper out-of-sample splits.
- **Multi-timeframe support** — 5m / 1h / 4h / 1d, with TF-aware spread filters.
- **Perpetual-futures simulator** — for "what if shorts and leverage were allowed?" research (not deployable from Germany under MiCAR).
- **Position recovery on restart, kill-switch with auto-resume, allocator drift tripwires** — production hardening, not a toy.

**Honest verdict from 30+ backtests across 4 timeframes:** the included technical strategies (RSI/BB/EMA/MACD-based) generate roughly zero gross edge per trade on Binance spot majors. After fees (~0.20% round-trip), the system bleeds. The **only** spot-legal positive-edge config we found was V6 PairsRotation on daily bars (~+0.3%/year). See [Research Findings](#research-findings) below.

This repo is published so others can:
1. **Re-use the architecture** for their own alpha experiments.
2. **Re-use the backtest harness** to validate their own strategies before risking capital.
3. **Avoid repeating the same investigation** — we already proved these specific strategies don't work at retail fees on Binance majors.

---

## Architecture overview

```
                          MasterCoordinator
                                 │
        ┌──────────────────┬─────┴────────┬─────────────────┐
        │                  │              │                 │
   OHLCVCache       CapitalAllocator   RiskManager     RegimeDetector
   (shared, RLock)  (per-strategy      (Bayesian Kelly  (ADX + ATR-pct
                     budgets +          shrinkage +      + EMA-align)
                     symbol locks +     inverse-vol)
                     correlation gate)
        │
   ┌────┴────┬────────┬─────────┐
   ▼         ▼        ▼         ▼
 MR Bot   Momentum  Breakout  SR Bot          AILayer + AIGate
 thread    thread    thread    thread         (regressor + scaler)
   │         │         │         │                  │
   └─────────┴───┬─────┴─────────┘                  │
                 │                                  │
                 ▼ each signal flows through:       │
        ┌────────────────────────────┐              │
        │ TIER 1: Hard Math Floor    │              │
        │   RR >= 1.5                │              │
        │   spread <= TF-appropriate │              │
        │   strength >= 0.50         │              │
        └────────┬───────────────────┘              │
                 │ pass                              │
                 ▼                                   │
        ┌────────────────────────────┐               │
        │ TIER 2: AIGate ◄───────────┼───────────────┘
        │   feature_drift check      │
        │   anomaly check            │
        │   predicted_pnl >= edge    │
        └────────┬───────────────────┘
                 │ pass
                 ▼
        ┌────────────────────────────┐
        │ TIER 3: CapitalAllocator   │
        │   global gates (DD, kill)  │
        │   symbol lock              │
        │   correlation gate (>0.75) │
        │   budget headroom          │
        └────────┬───────────────────┘
                 │ grant
                 ▼
              EXECUTE (post-only limit, 10s timeout, market fallback)
                 │
                 ▼  every rejection at any tier →
        ┌────────────────────────────┐
        │ shadow_signals table       │  ◄── ShadowResolver thread
        │ (features + forward-walked │      forward-walks OHLCV
        │  hypothetical PnL)         │      to mark win/loss/timeout
        └────────────────────────────┘
                 │
                 ▼
            AI training set = executed trades ∪ resolved shadows
                              (unbiased, 5× faster learning)
```

### Why this design

- **Three-tier filter (Math Floor → AI Gate → Allocator):** universal physics constraints first, learned ML filter second, portfolio constraints third. Each tier can fail-open independently.
- **Shadow Tracking:** the AI sees what *would have happened* on rejected setups, not just what actually executed. Eliminates the execution bias that kills naive supervised-learning bots.
- **AIGate decoupled from AILayer:** the gate is a pure observer of `AILayer.predict_pnl()`. AILayer can be hot-swapped or trained offline; AIGate handles all the fail-open logic.
- **Walk-forward backtest:** `backtest_vectorized.py` precomputes indicators once per symbol (O(1) per-bar lookup) and supports proper train/test splits to detect overfitting.

---

## Research findings

We ran **30+ backtests** across 4 timeframes (5m / 1h / 4h / 1d) with parameter sweeps on 7 distinct strategies. Here's the full result matrix:

### V5 strategies (RSI/BB/EMA/MACD-based, the "scalping classics")

| Strategy | 5m (90d, 11 sym) | 1h (365d) | 4h (730d) | 1d (1095d) |
|---|---|---|---|---|
| MeanReversion | −$0.18/trade | −$0.15/trade | −$0.31/trade | marginal |
| Momentum | −$0.20/trade | −$0.18/trade | −$0.07/trade | n/a |
| Breakout | −$0.18/trade | varies | small sample | marginal |
| SupportResistance | 0 trades (RR bug) → fixed → marginal | 0 trades | 0 trades | marginal |

**Verdict:** zero positive-edge configurations on V5 across all timeframes. The strategies' gross edge is approximately equal to the round-trip fee+slippage cost.

### V6 strategies (research-grade alternatives)

| Strategy | Approach | 4h (730d) | 1d (1095d) |
|---|---|---|---|
| **Capitulation** | Buy 3%+ drops below VWAP on volume spike + StochRSI cross | 2-6 signals/2yr — too rare | 0 signals (StochRSI cross window mismatched) |
| **PairsRotation** | Long the asset whose log-ratio vs BTC is >2σ below 30d mean | parametrically fragile, in-sample only | **+$2.24/trade, 35 trades over 3yr** ⭐ confirmed walk-forward |
| **TrendPullback** | Daily uptrend + 4h/1d pullback to EMA21 + bullish reclaim | −$0.38/trade | +$0.99/trade (13 trades, small sample) |

### AI gate evaluation (4h, 730d, proper walk-forward)

| Eval | Result |
|---|---|
| In-sample (data leak — was buggy initially) | +0.93% (fake — model saw the training data during Pass 2) |
| **Walk-forward (correct: train on first 70%, test on last 30%)** | **−0.25% AI-gated vs −0.13% baseline** |
| Holdout correlation `corr(predicted_pnl, actual_pnl)` | **−0.008** (statistically zero) |

**Verdict:** the 22-dim feature vector (RSI, BB, ATR, ADX, MACD, StochRSI, VWAP-distance, lagged returns, BTC lead-lag, regime ID...) does NOT carry out-of-sample alpha-discriminating information for these strategies on this venue. The earlier "+0.93%" result was data leakage — a cautionary tale about backtest methodology.

### Perpetual-futures research (theoretical — not deployable in Germany)

| Config | 1d, 1095d, 3× leverage | Notes |
|---|---|---|
| Longs only | **+2.09%** | PairsRotation hurt by leverage; Momentum +$277 |
| Shorts only | −4.71% | Crypto skewed up over the period; shorts structurally hard |
| Both directions | −1.69% | Shorts drag wins more than they help |
| **Momentum only, both directions** | **+$415 over 3yr (61.7% WR)** ⭐ | The strongest signal in the entire project — but perp-required |

### The verdict in one line

> **For retail spot crypto in 2026: technical indicators have been arbitraged. The architecture in this repo is excellent. The strategies in it are not.**

What MIGHT work for retail (not implemented here): funding-rate carry (requires perps), stablecoin yield, cross-exchange arb, on-chain signals, weekly trend-following with long holds.

---

## Setup

### Requirements
- Python 3.10+
- ~100 MB disk (more if you download backtest data)
- ~500 MB RAM during backtests

### Install
```bash
git clone https://github.com/knacker65/v5-crypto-scalper.git
cd v5-crypto-scalper
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Configure
```bash
cp .env.example .env
# Edit .env with your API keys (or leave blank for paper mode)
```

Key settings in [config.py](config.py):
- `FORCE_PAPER = True` — paper trading even with API keys present (start here!)
- `USE_SANDBOX = True` — Binance testnet vs live
- `SYMBOLS` — list of pairs to trade
- `ENABLE_TELEGRAM` — set to `False` if no Telegram bot
- `MAX_CONCURRENT_POSITIONS = 3` — portfolio cap
- `CORRELATION_BLOCK_THRESHOLD = 0.75` — reject correlated entries
- `RISK_KELLY_PRIOR_FRACTION = 0.005` — conservative baseline Kelly fraction

---

## Usage

### Run the live bot (paper mode by default)
```bash
python main.py
```
You should see `[MASTER] === COORDINATOR LOOP GESTARTET ===` once it's up.

### Run the integration shakedown (validates wiring, no real broker)
```bash
python test_integration_shakedown.py
```
Injects a `MockBroker`, forces synthetic Math Floor rejection / AI pass / TP1 partial exit / kill-switch path, and reports any failures. Should exit 0.

### Backtest a strategy

```bash
# Download 90 days of 5m bars
python backtest.py --timeframe 5m --days 90 --no-replay

# Vectorized replay (V5 strategies, all 4 timeframes supported)
python backtest_vectorized.py --timeframe 1d --days 1095 --strategy-set v5

# V6 strategies (Capitulation, PairsRotation, TrendPullback)
python backtest_vectorized.py --timeframe 1d --days 1095 --strategy-set v6 \
    --sweep "max_spread_pct=0.03,0.05,0.08"

# Parameter sweeps via the generic --sweep flag (cross-product of values)
python backtest_vectorized.py --timeframe 4h --days 730 \
    --sweep "momentum.rsi_min=55,60,65" \
    --sweep "momentum.ignition_mult=1.5,2.0,2.5"
```

### Train AI on backtest data + honest walk-forward
```bash
python train_and_eval_ai.py --timeframe 4h --days 730 --edge-floor 0.005
```
Pass 1 captures (features, realised_pnl) for every signal; trains on the first 70% chronologically; Pass 2A runs no-AI baseline on the last 30%; Pass 2B runs AI-gated on the same last 30%. Apples-to-apples.

### Perpetual-futures research simulator
```bash
python backtest_perps.py --timeframe 1d --days 1095 --leverage 3.0
python backtest_perps.py --longs-only      # isolate long-side edge
python backtest_perps.py --shorts-only     # isolate short-side edge
```

---

## Project structure

```
.
├── main.py                          # entry point
├── master_coordinator.py            # hub: instantiates everything, runs the loop
├── strategy_bot.py                  # per-strategy thread + HardMathFloor + execution
├── strategy_base.py                 # Signal dataclass, BaseStrategy
│
├── breakout_strategy.py             # V5: TTM-squeeze + dual-path retest
├── mean_reversion_strategy.py       # V5: VWAP-distance + StochRSI divergence
├── momentum_strategy.py             # V5: MACD acceleration + volume ignition
├── support_resistance_strategy.py   # V5: multi-fractal + MTF confluence
├── v6_strategies.py                 # V6: Capitulation, PairsRotation, TrendPullback
│
├── ai_layer.py                      # AILayer + AIGate + FeatureBuilder + AIDecision
├── ai_monitor.py                    # observability: drift / decay / anomaly / SLA
│
├── broker.py                        # CCXT wrapper + paper mode + post-only fallback
├── ohlcv_cache.py                   # thread-safe shared bar cache (RLock)
├── capital_allocator.py             # per-strategy budgets + symbol locking
├── risk_manager.py                  # Bayesian Kelly shrinkage + inverse-vol sizing
├── regime_detector.py               # ADX + ATR-percentile + EMA-alignment classifier
├── multi_symbol_rotator.py          # capital rotation across symbols
├── fees.py                          # maker/taker rates, two-rate net_pnl
├── database.py                      # SQLite layer (trades + shadow_signals + retrain_events)
│
├── indicators.py                    # all primitive indicators (RSI, BB, ATR, ADX, ...)
├── telegram_notifier.py             # /panic, /shadow_stats, /stats, /ai commands
├── dashboard.py                     # Flask + Plotly equity-curve view
│
├── backtest.py                      # OHLCV downloader + legacy replay
├── backtest_vectorized.py           # fast (10-20× speedup) walk-forward harness
├── backtest_perps.py                # perp-economics research simulator
├── train_and_eval_ai.py             # AI training + walk-forward gate evaluation
│
├── test_integration_shakedown.py    # synthetic crash test for the whole pipeline
├── _smoke_phase11.py                # Phase-1.1 breakout state-machine smoke test
│
├── TODO.md                          # full development roadmap (V5.0 → V6 research)
├── config.py                        # all knobs in one place
├── requirements.txt                 # pip dependencies
└── LICENSE                          # MIT
```

---

## Tripwires and operational hardening

The bot exposes four health tripwires (logged + Telegram if configured):

1. **Shadow-to-execution ratio** — warns after 4h if shadow_signals count < 2× executed trades (Math Floor too loose or signal flow dry).
2. **AI inference latency SLA** — warns if `predict_pnl` exceeds 50ms (CPU starvation or model bloat).
3. **Feature drift** — warns if >30% of features are zero/NaN in any feature vector (OHLCV ingestion broken).
4. **Allocator drift** — every 100 cycles, asserts `sum(committed) + free ≈ balance` within $0.05 + 10% of committed. If broken, sends `[CRITICAL] CAPITAL DESYNC DETECTED` to Telegram.

Position recovery on restart: if the bot crashes with open positions, on restart `MasterCoordinator._recover_persisted_positions()` rebuilds `bot.positions` from the `positions` SQLite table and re-claims allocator slots. SL/TP are reconstructed from `config.py` defaults — review immediately via `/positions` after any restart.

Kill-switch (`/panic` on Telegram): closes all positions, engages 1-hour cooldown, auto-resumes. Auto-DD trigger (drawdown > 20%) uses indefinite cooldown — requires manual `/resume`.

---

## What's NOT in this repo

- Trained AI models (`.joblib` files in `models/`) — regenerate via `train_and_eval_ai.py`.
- Backtest OHLCV data (`backtest_data/`) — regenerate via `python backtest.py --timeframe <tf> --days <n> --no-replay`.
- Any `.env`, `.db`, `.log` — secrets and private state.
- The original V4.4d code (`Aibot/_archive_v44d/`) — that snapshot exists locally for reference; not in the public repo.

---

## Disclaimer

**This software is research and educational material. It is NOT financial advice.**

The included strategies have been backtested and found to NOT generate alpha on Binance spot majors at retail fees. Running this bot with real capital may result in loss of funds.

Recommended path for anyone forking:
1. Run integration shakedown — confirm wiring works on your machine.
2. Run V6 daily backtest — reproduce the findings yourself.
3. **Build new alpha** before deploying any capital. The architecture is the gift; the strategies are the cautionary tale.
4. Paper-trade for at least 30 days before considering testnet.
5. Testnet for at least 30 days before considering live.
6. Start live with a position size you can afford to lose.

Do not connect API keys with withdrawal permissions.

---

## Contributing

Pull requests welcome, especially for:
- New strategy implementations with proper walk-forward backtest evidence.
- Cross-market features (funding rate, OI, on-chain flows) wired into FeatureBuilder.
- Backtest framework improvements (better TP/SL fill simulation, slippage models).
- Documentation fixes.

Please open an issue first to discuss any large-scope changes.

---

## License

MIT — see [LICENSE](LICENSE).

Built by [knacker65](https://github.com/knacker65) with substantial assistance from Claude (Anthropic).
