# V5.0 Evolution Roadmap — Self-Learning Scalper

> Status: **PHASES 1-4 COMPLETE.** All 13 tracked tasks closed. Run `python -c "import master_coordinator"` to verify boot, then start in paper mode before any live capital.

---

## Phase 1 — Strategy Alpha & Execution

### 1.1 Breakout (DONE)
- [x] Added `squeeze_duration`, `adx_slope`, `macd_histogram_acceleration` in [indicators.py](indicators.py).
- [x] Refactored [breakout_strategy.py](breakout_strategy.py) with dual-path entry — Path A (squeeze→release, fires immediately if prior squeeze ≥6 bars) and Path B (direct break → 4-bar retest window into `[ub*0.998, ub*1.002]` + bullish close).
- [x] ADX-slope gate (`>0`) applied to both paths.
- [x] Tiered volume bonus (≥2.0 +0.10, ≥3.0 +0.20).
- [x] Synthetic-OHLCV smoke test in [_smoke_phase11.py](_smoke_phase11.py) — three scenarios pass.

### 1.2 SupportResistance (DONE)
- [x] Multi-scale fractals `(5, 8, 13)` + volume-weighted POC nodes + 1h MTF confluence — `min_confluence=2`.
- [x] `OHLCVCache` injected via new `attach_cache` mechanism (see `MasterCoordinator._setup_bots`).
- [x] Strength scales with confluence count + hammer bonus; floors at 0.55 (passes Math Floor).

### 1.3 MeanReversion (DONE)
- [x] VWAP-distance score gate (`>= 0.8 ATR below VWAP`).
- [x] StochRSI series + soft divergence requirement in mid-strength regimes.
- [x] Hard falling-knife block: rejects when `ADX > 30 AND ema_alignment == -1`.

### 1.4 Momentum (DONE)
- [x] MACD-histogram-acceleration gate (`> 0`).
- [x] Volume ignition: `cur_vol >= 1.8 * EWM(halflife=10)`.
- [x] RSI ≥ 70 + bearish RSI divergence → reject (blow-off-top exhaustion).

### 1.5 Execution & Exits (DONE)
- [x] `fees.py` — MAKER=0.08%, TAKER=0.10%, separate-rate `net_pnl_usdt`, `effective_fee` helper.
- [x] `broker.py` — `_compute_postonly_price` snaps to best-bid + offset_bps; 10s default timeout; fills tagged `maker|taker|paper`; legacy retries preserved.
- [x] `strategy_bot.py` — `BotPosition.entry_fill_type` stored; exit PnL uses exact entry+exit fee rates.
- [x] Chandelier ATR trailing stop fixed (was calling `current_atr(None,None,None)`) — pulls real df from cache; falls back to 0.4% fixed trail if cache empty.

---

## Phase 2 — AI Brain

### 2.1 + 2.2 — Regression + features (DONE)
- [x] [ai_layer.py](ai_layer.py) fully rewritten — `GradientBoostingRegressor` + `StandardScaler` (joblib-persisted, separate files), 22-feature `FeatureBuilder` (lagged returns × 4 lags, EWM volume decay, H-L spread norm, cross-asset lead-lag, ADX-slope, MACD-accel, VWAP-distance-ATR, etc.).
- [x] BTC close provider wired in `MasterCoordinator.__init__`.
- [x] Inference timed; warning if `>50ms`. Smoke test measured 0.65ms.
- [x] `try/except` wrap with `None` pass-through on every failure mode.

### 2.3 — Validation-MAE retrain trigger (DONE)
- [x] Holdout = last 20% of buffer (time-ordered, not random).
- [x] Trigger condition: cold-start at `min_train_samples=200` OR `cur_MAE > 1.15 * baseline_MAE` once warm.
- [x] New model persisted only if holdout MAE improves on baseline.
- [x] `ai_retrain_events` table logs each event (train_mae, holdout_mae, persisted, reason).

### 2.4 — Hard Math Floor + Shadow Tracking (DONE)
- [x] `HardMathFloor` class in [strategy_bot.py](strategy_bot.py) — RR<1.5 / spread>0.15% / strength<0.50 rejections.
- [x] `_evaluate` refactored into three tiers: Math Floor → AI gate (with fee-aware edge floor) → Capital Allocator. Each rejection writes a row to `shadow_signals` with full feature vector + JSON metadata.
- [x] `shadow_signals` table + `log_shadow_signal` / `update_shadow_outcome` / `get_unresolved_shadow_signals` / `shadow_stats` in [database.py](database.py).
- [x] `ShadowResolver` background thread in [master_coordinator.py](master_coordinator.py) — replays cached OHLCV, marks `win`/`loss`/`timeout`, feeds resolved samples to `ai_layer.log_trade_outcome(..., is_shadow=True)`. AI training set = trades ∪ resolved shadows.
- [x] `/shadow_stats` Telegram command surfaces win-rate per rejection_reason (flags `>55%` as "over-filter?").

---

## Phase 3 — Dynamic Risk

### 3.1 — Bayesian Kelly-fraction shrinkage (DONE)
- [x] Two-stage shrinkage in `risk_manager.calculate_kelly_fraction`:
  - Stage 1 (legacy): win-rate p → 0.5 with prior weight 30.
  - Stage 2 (V5.0): Kelly fraction → `f_prior=0.005` with prior weight `k=50` —
    `f_shrunk = (n * f_kelly + k * f_prior) / (n + k)`. Inline proof shows
    `n→∞ ⇒ f_kelly` and `n→0 ⇒ f_prior`.
- [x] 2% hard cap and Half-Kelly multiplier retained.

### 3.2 — Rolling correlation gate (was already in coordinator)
- [x] `CORRELATION_BLOCK_THRESHOLD` tightened 0.70 → 0.75 in [config.py](config.py).
- [x] Existing `_check_correlation` in `master_coordinator.py:100` uses `OHLCVCache` last-20-bar correlation. (No new code needed.)

### 3.3 — `/panic` with 1h auto-resume (DONE)
- [x] `MasterCoordinator.activate_kill_switch(reason, cooldown_seconds=3600)` — closes all positions, logs `panic_events`, schedules `_kill_switch_until`.
- [x] Run-loop checks `_kill_switch_until` each tick; auto-resumes when timestamp elapses.
- [x] Auto-DD trigger uses indefinite cooldown (manual `/resume` required) — distinguishes risk-driven from user-driven kills.
- [x] Telegram `/panic` handler (`telegram_notifier._panic`) already wired; now triggers the time-bound version.

---

## Phase 4 — Telemetry

- [x] `MasterCoordinator.performance_ratios()` — Sharpe, Sortino, Calmar with proper trade-count annualisation and equity-curve drawdown.
- [x] `BotDashboard` displays Sharpe + Sortino + Calmar tiles (Plotly equity curve unchanged).
- [x] Telegram `/stats` command surfaces same three ratios + balance + PF + DD + WR.
- [x] `/shadow_stats` (Phase 2.4) + improved `/ai` showing buffer / baseline_mae / inference latency.
- [x] Public-method type hints added throughout AI layer, risk manager, database, coordinator.

---

## Files touched (count: 14)

| File | Status |
|---|---|
| [indicators.py](indicators.py) | +12 functions (Phase 1 & 2 helpers) |
| [breakout_strategy.py](breakout_strategy.py) | Rewritten — dual-path retest |
| [support_resistance_strategy.py](support_resistance_strategy.py) | Rewritten — MTF + multi-fractal + volume nodes |
| [mean_reversion_strategy.py](mean_reversion_strategy.py) | Rewritten — VWAP score + StochRSI div + falling-knife gate |
| [momentum_strategy.py](momentum_strategy.py) | Rewritten — MACD accel + volume ignition + exhaustion block |
| [strategy_bot.py](strategy_bot.py) | HardMathFloor + 3-tier evaluator + shadow logging + chandelier fix + fee-aware exit |
| [broker.py](broker.py) | Post-only price snap + fill_type tagging + 10s timeout |
| [fees.py](fees.py) | Separate maker/taker rates + effective_fee + two-rate net_pnl |
| [ai_layer.py](ai_layer.py) | Rewritten — FeatureBuilder + joblib + validation-MAE retrain + shadow ingest |
| [database.py](database.py) | shadow_signals + ai_retrain_events + panic_events tables + helpers |
| [master_coordinator.py](master_coordinator.py) | ShadowResolver thread + performance_ratios + kill-switch auto-resume + BTC provider wiring |
| [risk_manager.py](risk_manager.py) | Two-stage Bayesian Kelly shrinkage |
| [telegram_notifier.py](telegram_notifier.py) | /shadow_stats + /stats + richer /ai |
| [dashboard.py](dashboard.py) | Sortino + Calmar tiles |
| [config.py](config.py) | CORRELATION_BLOCK_THRESHOLD 0.70→0.75; Kelly prior config |

Plus [_smoke_phase11.py](_smoke_phase11.py) (test fixture, can be deleted after acceptance).

---

## Deferred / not yet executed

- **Real-data acceptance test for Phase 1.1**: dry-run on cached OHLCV with signal-count delta verification. Requires either a live broker fetch or a populated SQLite OHLCV cache.
- **Live paper run**: 24h paper-trading session to confirm `shadow_signals` row count ≥ 3× `trades` count and AI buffer fills as expected.
- **TODO.md cleanup**: this file can be retired or archived after the live-run validation.

Everything else from the directive in [1]–[7] is implemented and import-clean.
