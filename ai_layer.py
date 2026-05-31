"""ai_layer.py — V5.0 meta-labeler.

A self-learning regressor that predicts expected realised PnL (%) for a candidate
long signal. The downstream gate in strategy_bot.py rejects signals whose predicted
PnL is smaller than the fees + slippage + minimum-edge floor.

Architecture:
  - GradientBoostingRegressor on a fixed-order feature vector.
  - StandardScaler fit on training data; persisted alongside the model.
  - Persisted via joblib (small, fast, picklable).
  - Validation-MAE-triggered retraining (see should_retrain / retrain).
  - Inference wrapped in try/except + timed; failures yield None (pass-through).

Anomaly detection (IsolationForest) is kept as a secondary filter: a candidate
whose feature vector looks like nothing the model has been trained on is
treated as out-of-distribution and gated.
"""
from __future__ import annotations

import os
import time
import json
import logging
import sqlite3
import threading
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any, Tuple

import numpy as np
import pandas as pd

try:
    import joblib
except Exception:  # pragma: no cover — joblib is in requirements but be safe
    joblib = None  # type: ignore

from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

import indicators as ind
from config import (
    ENABLE_AI_META_LABELING,
    AI_RETRAIN_TRADES_THRESHOLD,
    AI_MIN_PNL_PRED_THRESHOLD,
    DB_FILE,
)

logger = logging.getLogger("V4AI")

# Floor below which the AI must predict a profitable edge to let a trade through.
# Round-trip fees (maker + taker) + 2× slippage + 10 bps target edge.
# Caller can override via AIGate(edge_floor=...).
DEFAULT_EDGE_FLOOR = 0.0008 + 0.0010 + 2 * 0.0005 + 0.0010  # = 0.0038 (0.38%)


# Fixed feature order. Changing this invalidates persisted models — bump MODEL_VERSION.
MODEL_VERSION = 2
FEATURE_NAMES: Tuple[str, ...] = (
    "signal_strength",
    "rsi",
    "vol_ratio_20",
    "vol_ewm_ratio",
    "hl_spread_norm",
    "spread_pct",
    "ret_1", "ret_3", "ret_5", "ret_10",
    "atr_pct",
    "adx", "adx_slope",
    "ema_align",
    "bb_position",
    "bb_width_percentile",
    "stoch_k",
    "macd_hist", "macd_accel",
    "vwap_dist_atr",
    "leadlag_btc_1",
    "regime_id",
)

# Numeric mapping for the regime string emitted by RegimeDetector.
_REGIME_MAP: Dict[str, int] = {
    'mean_reversion': 0, 'trending_up': 1, 'trending_down': 2,
    'high_volatility': 3, 'low_volatility': 4, 'neutral': 5,
}

# Inference must stay under 50ms (per single-VPS constraint). Logged if exceeded.
_INFERENCE_SLA_MS = 50.0


@dataclass
class TrainingSample:
    features: List[float]
    realised_pnl_pct: float
    is_shadow: bool = False  # tag so we can audit train-set composition


@dataclass
class AIMetrics:
    last_train_n: int = 0
    last_train_mae: float = 0.0
    baseline_mae: float = 0.0
    last_predict_ms: float = 0.0
    predict_failures: int = 0
    retrain_count: int = 0
    last_retrain_ts: Optional[float] = None


class FeatureBuilder:
    """Build a fixed-order feature vector from an OHLCV dataframe + signal metadata.

    Order MUST match FEATURE_NAMES. Returns None on any extraction error
    (caller pass-throughs).
    """

    def __init__(self, btc_close_provider=None):
        # Optional callable returning latest BTC close series (pd.Series) for lead-lag.
        # Coordinator wires this in if BTC is in symbol list.
        self._btc_close_provider = btc_close_provider

    def attach_btc_provider(self, fn):
        self._btc_close_provider = fn

    def build(self, df: pd.DataFrame, signal_strength: float, regime: str,
              extra: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
        try:
            if df is None or len(df) < 30:
                return None
            c, h, l, v = df['close'], df['high'], df['low'], df['volume']
            extra = extra or {}

            rsi = ind.calculate_rsi(c, 14) or 50.0
            vol_ratio_20 = ind.volume_ratio(v, 20)
            ewm_vol = ind.volume_ewm_decay(v, halflife=10)
            vol_ewm_ratio = float(v.iloc[-1] / max(1e-10, ewm_vol))
            hl_spread = ind.high_low_spread_norm(h, l, c, lookback=20)
            spread_pct = ind.current_spread_pct(h, l, c)
            rets = ind.lagged_returns(c, lags=(1, 3, 5, 10))
            atr_pct, _ = ind.atr_percentile(h, l, c, 14, 100)
            adx, _, _ = ind.calculate_adx(h, l, c, 14)
            adx_slp = ind.adx_slope(h, l, c, period=14, lookback=3)
            ema_align = ind.ema_alignment(c, 9, 21)
            bb_pos = ind.bb_position(c, 20, 2.0)
            bb_width_pct = ind.bb_width_percentile(c, 100)
            k_series, _ = ind.stoch_rsi_series(c, 14)
            stoch_k = float(k_series.iloc[-1]) if not pd.isna(k_series.iloc[-1]) else 50.0
            macd_df = ind.macd(c)
            macd_hist = float(macd_df['histogram'].iloc[-1])
            macd_acc = ind.macd_histogram_acceleration(c)
            vwap_val = ind.vwap(h, l, c, v, 50)
            atr_abs = ind.current_atr(h, l, c, 14)
            vwap_dist = ind.vwap_distance_score(c, vwap_val, atr_abs)

            leadlag = 0.0
            if self._btc_close_provider is not None:
                try:
                    btc_close = self._btc_close_provider()
                    if btc_close is not None and len(btc_close) >= 25:
                        leadlag = ind.cross_asset_leadlag(btc_close, c, lag=1, lookback=20)
                except Exception:
                    leadlag = 0.0

            regime_id = float(_REGIME_MAP.get(regime, 5))

            # Coerce each field through float() then nan-scrub. Defense in depth:
            # individual indicator helpers already handle NaN, but a final pass
            # guarantees sklearn never sees NaN/Inf even if a future helper regresses.
            row = [
                float(signal_strength), float(rsi),
                float(vol_ratio_20), float(vol_ewm_ratio),
                float(hl_spread), float(spread_pct),
                float(rets["ret_1"]), float(rets["ret_3"]),
                float(rets["ret_5"]), float(rets["ret_10"]),
                float(atr_pct), float(adx), float(adx_slp),
                float(ema_align), float(bb_pos), float(bb_width_pct),
                float(stoch_k), float(macd_hist), float(macd_acc),
                float(vwap_dist), float(leadlag), regime_id,
            ]
            assert len(row) == len(FEATURE_NAMES), "feature count drift"
            arr = np.array(row, dtype=float).reshape(1, -1)
            # nan_to_num: NaN -> 0, +Inf -> large finite, -Inf -> small finite.
            # Keeps sklearn predictions stable on first-few-bars / degenerate dfs.
            arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
            return arr
        except Exception as e:
            logger.debug(f"[AI] feature build failed: {e}")
            return None


class AILayer:
    """Meta-labelling layer.

    Pass-through on any failure — the bot must never crash because the AI hiccups.
    Hard Math Floor in strategy_bot.py runs regardless of AI state.
    """

    def __init__(
        self,
        model_dir: str = "models",
        min_train_samples: int = 200,
        retrain_count_threshold: int = AI_RETRAIN_TRADES_THRESHOLD,
        mae_degradation_factor: float = 1.15,
        holdout_fraction: float = 0.20,
    ):
        self.enabled: bool = ENABLE_AI_META_LABELING
        self.model_dir = model_dir
        os.makedirs(self.model_dir, exist_ok=True)
        self.model_path = os.path.join(self.model_dir, "meta_labeler.joblib")
        self.scaler_path = os.path.join(self.model_dir, "scaler.joblib")
        self.anomaly_path = os.path.join(self.model_dir, "anomaly.joblib")
        self.meta_path = os.path.join(self.model_dir, "meta.json")

        self.min_train_samples = min_train_samples
        self.retrain_count_threshold = retrain_count_threshold
        self.mae_degradation_factor = mae_degradation_factor
        self.holdout_fraction = holdout_fraction

        self.pnl_model: Optional[GradientBoostingRegressor] = None
        self.scaler: Optional[StandardScaler] = None
        self.anomaly_model: Optional[IsolationForest] = None

        # In-memory accumulator of (features, realised_pnl_pct) since last retrain.
        self.trade_buffer: List[TrainingSample] = []
        self.metrics = AIMetrics()
        self.fb = FeatureBuilder()
        self.lock = threading.RLock()

        self._init_db()
        self._load()

    # ---------- persistence ----------

    def _init_db(self):
        try:
            conn = sqlite3.connect(DB_FILE, timeout=30)
            try: conn.execute("PRAGMA busy_timeout=30000")
            except Exception: pass
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ai_retrain_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    n_samples INTEGER,
                    train_mae REAL,
                    holdout_mae REAL,
                    previous_baseline_mae REAL,
                    persisted INTEGER,
                    reason TEXT
                )
                """
            )
            conn.commit()
            conn.close()
        except Exception as e:
            logger.debug(f"[AI] retrain-table init: {e}")

    def _load(self):
        if joblib is None:
            return
        try:
            if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
                self.pnl_model = joblib.load(self.model_path)
                self.scaler = joblib.load(self.scaler_path)
                if os.path.exists(self.anomaly_path):
                    self.anomaly_model = joblib.load(self.anomaly_path)
                if os.path.exists(self.meta_path):
                    with open(self.meta_path) as f:
                        meta = json.load(f)
                    if meta.get("model_version") != MODEL_VERSION:
                        logger.warning("[AI] model_version mismatch — discarding old model")
                        self.pnl_model = None
                        self.scaler = None
                        return
                    self.metrics.baseline_mae = float(meta.get("baseline_mae", 0.0))
                    self.metrics.last_train_n = int(meta.get("last_train_n", 0))
                    self.metrics.retrain_count = int(meta.get("retrain_count", 0))
                logger.info(f"[AI] loaded model (n={self.metrics.last_train_n}, baseline_mae={self.metrics.baseline_mae:.5f})")
        except Exception as e:
            logger.warning(f"[AI] load failed: {e}")
            self.pnl_model = None
            self.scaler = None

    def _save(self):
        if joblib is None:
            return
        try:
            joblib.dump(self.pnl_model, self.model_path)
            joblib.dump(self.scaler, self.scaler_path)
            if self.anomaly_model is not None:
                joblib.dump(self.anomaly_model, self.anomaly_path)
            with open(self.meta_path, "w") as f:
                json.dump({
                    "model_version": MODEL_VERSION,
                    "baseline_mae": self.metrics.baseline_mae,
                    "last_train_n": self.metrics.last_train_n,
                    "retrain_count": self.metrics.retrain_count,
                    "feature_names": list(FEATURE_NAMES),
                }, f, indent=2)
        except Exception as e:
            logger.warning(f"[AI] save failed: {e}")

    # ---------- inference ----------

    def extract_features(self, df: pd.DataFrame, signal_strength: float, regime: str,
                          extra: Optional[Dict[str, Any]] = None) -> Optional[np.ndarray]:
        return self.fb.build(df, signal_strength, regime, extra)

    def predict_pnl(self, features: Optional[np.ndarray]) -> Optional[float]:
        """Return predicted realised PnL (%). None = pass-through (bot proceeds).

        - Cold model: None (pass-through). Hard Math Floor still runs.
        - Inference >50ms: warning logged, value still returned.
        - Any exception: None + failure counter.
        """
        if not self.enabled or self.pnl_model is None or self.scaler is None or features is None:
            return None
        try:
            t0 = time.perf_counter()
            with self.lock:
                X = self.scaler.transform(features)
                pred = float(self.pnl_model.predict(X)[0])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.metrics.last_predict_ms = dt_ms
            if dt_ms > _INFERENCE_SLA_MS:
                logger.warning(f"[AI] inference {dt_ms:.1f}ms exceeds {_INFERENCE_SLA_MS:.0f}ms SLA")
            return pred
        except Exception as e:
            self.metrics.predict_failures += 1
            logger.debug(f"[AI] predict failed: {e}")
            return None

    def is_anomaly(self, features: Optional[np.ndarray]) -> bool:
        if not self.enabled or self.anomaly_model is None or self.scaler is None or features is None:
            return False
        try:
            with self.lock:
                X = self.scaler.transform(features)
                return int(self.anomaly_model.predict(X)[0]) == -1
        except Exception:
            return False

    # ---------- training feedback ----------

    def log_trade_outcome(self, features: Optional[np.ndarray], realised_pnl_pct: float,
                          is_shadow: bool = False):
        if features is None:
            return
        with self.lock:
            self.trade_buffer.append(TrainingSample(
                features=features.ravel().tolist(),
                realised_pnl_pct=float(realised_pnl_pct),
                is_shadow=is_shadow,
            ))
            if self.should_retrain():
                self.retrain()

    def should_retrain(self) -> bool:
        """Validation-MAE-based trigger.

        - Cold start: retrain as soon as we have `min_train_samples` accumulated.
        - Warm: trigger when buffer reaches `retrain_count_threshold` AND current
          MAE on a rolling hold-out exceeds `mae_degradation_factor * baseline_mae`.
          We only check the MAE condition once we have at least a few thousand
          fresh predictions — until then count alone suffices.
        """
        n = len(self.trade_buffer)
        if self.pnl_model is None and self.scaler is None:
            return n >= self.min_train_samples
        if n < self.retrain_count_threshold:
            return False
        # Quick rolling-MAE check: compare last-`retrain_count_threshold` predictions
        # against their realised outcomes.
        try:
            recent = self.trade_buffer[-self.retrain_count_threshold:]
            X = np.array([t.features for t in recent], dtype=float)
            y = np.array([t.realised_pnl_pct for t in recent], dtype=float)
            if self.scaler is not None:
                X = self.scaler.transform(X)
            preds = self.pnl_model.predict(X)
            cur_mae = float(mean_absolute_error(y, preds))
            if self.metrics.baseline_mae <= 0:
                # Establish baseline lazily on first eligible check.
                self.metrics.baseline_mae = cur_mae
                return False
            return cur_mae > self.metrics.baseline_mae * self.mae_degradation_factor
        except Exception:
            # If validation fails, fall back to count-only trigger.
            return n >= self.retrain_count_threshold * 2

    def retrain(self):
        """Fit a fresh model on the full buffer, evaluate on a time-ordered hold-out,
        and only persist if the hold-out MAE improves on the baseline.

        Hold-out = last `holdout_fraction` of buffer (time-ordered). Random shuffling
        is wrong here because samples are time-correlated.
        """
        with self.lock:
            buf = list(self.trade_buffer)
        if len(buf) < self.min_train_samples:
            logger.info(f"[AI] retrain skipped — only {len(buf)} samples (<{self.min_train_samples})")
            return

        try:
            X_all = np.array([t.features for t in buf], dtype=float)
            y_all = np.array([t.realised_pnl_pct for t in buf], dtype=float)
            n = len(buf)
            n_holdout = max(20, int(n * self.holdout_fraction))
            X_train, X_hold = X_all[:-n_holdout], X_all[-n_holdout:]
            y_train, y_hold = y_all[:-n_holdout], y_all[-n_holdout:]

            scaler = StandardScaler().fit(X_train)
            X_train_s = scaler.transform(X_train)
            X_hold_s = scaler.transform(X_hold)

            model = GradientBoostingRegressor(
                n_estimators=200, max_depth=3, learning_rate=0.05,
                subsample=0.9, random_state=42,
            )
            model.fit(X_train_s, y_train)
            train_mae = float(mean_absolute_error(y_train, model.predict(X_train_s)))
            holdout_mae = float(mean_absolute_error(y_hold, model.predict(X_hold_s)))

            anomaly = IsolationForest(contamination=0.05, random_state=42).fit(X_train_s)

            previous_baseline = self.metrics.baseline_mae
            persist = (previous_baseline <= 0) or (holdout_mae <= previous_baseline)

            reason = "cold_start" if self.pnl_model is None else "mae_degradation"

            if persist:
                with self.lock:
                    self.pnl_model = model
                    self.scaler = scaler
                    self.anomaly_model = anomaly
                    self.metrics.baseline_mae = holdout_mae
                    self.metrics.last_train_mae = train_mae
                    self.metrics.last_train_n = n
                    self.metrics.retrain_count += 1
                    self.metrics.last_retrain_ts = time.time()
                    self.trade_buffer = []
                self._save()
                logger.info(
                    f"[AI] retrain PERSISTED — n={n}, train_mae={train_mae:.5f}, "
                    f"holdout_mae={holdout_mae:.5f} (prev_baseline={previous_baseline:.5f})"
                )
            else:
                logger.warning(
                    f"[AI] retrain DISCARDED — holdout_mae={holdout_mae:.5f} > "
                    f"baseline={previous_baseline:.5f}. Keeping old model."
                )

            self._record_retrain_event(n, train_mae, holdout_mae, previous_baseline, persist, reason)
        except Exception as e:
            logger.error(f"[AI] retrain failed: {e}")

    def _record_retrain_event(self, n, train_mae, holdout_mae, baseline, persisted, reason):
        try:
            conn = sqlite3.connect(DB_FILE, timeout=30)
            try: conn.execute("PRAGMA busy_timeout=30000")
            except Exception: pass
            conn.execute(
                "INSERT INTO ai_retrain_events "
                "(timestamp, n_samples, train_mae, holdout_mae, previous_baseline_mae, persisted, reason) "
                "VALUES (datetime('now'), ?, ?, ?, ?, ?, ?)",
                (n, train_mae, holdout_mae, baseline, 1 if persisted else 0, reason),
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    # ---------- backwards-compat for V4.4d callers ----------

    @property
    def last_retrain_count(self) -> int:
        # Legacy alias preserved for telegram_notifier._ai etc.
        return self.metrics.retrain_count

    # ---------- diagnostics ----------

    def feature_drift_pct(self, features: Optional[np.ndarray]) -> float:
        """Returns the percentage of features that are zero or NaN.
        Used by the master coordinator tripwire — >30% indicates bad data ingestion.
        """
        if features is None:
            return 100.0
        arr = features.ravel()
        if arr.size == 0:
            return 100.0
        bad = np.isnan(arr) | (arr == 0)
        return float(bad.sum() / arr.size * 100.0)

    # ---------- status ----------

    def status(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled,
            "model_warm": self.pnl_model is not None,
            "buffer_size": len(self.trade_buffer),
            "last_train_n": self.metrics.last_train_n,
            "baseline_mae": round(self.metrics.baseline_mae, 6),
            "last_predict_ms": round(self.metrics.last_predict_ms, 2),
            "predict_failures": self.metrics.predict_failures,
            "retrain_count": self.metrics.retrain_count,
        }


# ---------------------------------------------------------------------------
# AIGate — the Tier-2 filter wrapper.
# ---------------------------------------------------------------------------

@dataclass
class AIDecision:
    """Result of AIGate.evaluate_signal."""
    passed: bool
    reason: str
    features: Optional[np.ndarray] = None
    predicted_pnl: Optional[float] = None


class AIGate:
    """Encapsulates the AI-driven decision step.

    Three failure modes all fail-open (passed=True) so the bot never crashes
    on AI hiccups. The Hard Math Floor still runs separately in StrategyBot.

    Call site:
        gate = AIGate(ai_layer, edge_floor=...)
        decision = gate.evaluate_signal(df, signal_strength, regime)
        if not decision.passed:  log shadow with decision.reason ; return
    """

    # Feature-drift tripwire — log a warning if more than this fraction of features
    # are zero/NaN. Above ~30% almost always indicates bad data ingestion.
    DRIFT_WARN_PCT = 30.0
    _DRIFT_LOG_THROTTLE_SEC = 60.0

    def __init__(self, ai_layer: Optional[AILayer], edge_floor: float = DEFAULT_EDGE_FLOOR):
        self.ai_layer = ai_layer
        self.edge_floor = edge_floor
        self.stats = {
            'evaluated': 0, 'passed': 0,
            'rej_anomaly': 0, 'rej_predicted_pnl': 0,
            'passthrough_disabled': 0, 'passthrough_cold': 0,
            'passthrough_features': 0,
            'drift_warnings': 0,
        }
        self._last_drift_log = 0.0

    def evaluate_signal(self, df: pd.DataFrame, signal_strength: float,
                         regime: str = 'neutral',
                         extra: Optional[Dict[str, Any]] = None) -> AIDecision:
        """Run feature extraction + anomaly check + PnL prediction.

        Returns AIDecision. Callers use `decision.features` for shadow logging
        regardless of pass/fail.
        """
        self.stats['evaluated'] += 1

        # Pass-through #1: AI disabled or missing
        if self.ai_layer is None or not getattr(self.ai_layer, 'enabled', False):
            self.stats['passthrough_disabled'] += 1
            return AIDecision(True, "ai_disabled")

        # Feature extraction
        try:
            features = self.ai_layer.extract_features(df, signal_strength, regime, extra)
        except Exception as e:
            logger.debug(f"[AIGate] feature build error: {e}")
            features = None

        if features is None:
            self.stats['passthrough_features'] += 1
            return AIDecision(True, "ai_features_unavailable")

        # Feature-drift tripwire — log once per 60s when too many features are zero/NaN.
        try:
            if self.ai_layer is not None:
                drift_pct = self.ai_layer.feature_drift_pct(features)
                if drift_pct > self.DRIFT_WARN_PCT:
                    self.stats['drift_warnings'] += 1
                    now = time.time()
                    if now - self._last_drift_log > self._DRIFT_LOG_THROTTLE_SEC:
                        self._last_drift_log = now
                        logger.warning(
                            f"[TRIPWIRE feature_drift] {drift_pct:.1f}% of features are zero/NaN "
                            f"(>{self.DRIFT_WARN_PCT:.0f}%) — check OHLCV ingestion"
                        )
        except Exception:
            pass

        # Anomaly check
        try:
            if self.ai_layer.is_anomaly(features):
                self.stats['rej_anomaly'] += 1
                return AIDecision(False, "ai_anomaly", features=features)
        except Exception as e:
            logger.debug(f"[AIGate] anomaly check error: {e}")
            # fall through; treat as non-anomalous

        # PnL prediction
        try:
            pred = self.ai_layer.predict_pnl(features)
        except Exception as e:
            logger.debug(f"[AIGate] predict error: {e}")
            pred = None

        if pred is None:
            # Cold model or inference failure — pass-through. Hard Math Floor still runs.
            self.stats['passthrough_cold'] += 1
            return AIDecision(True, "ai_cold_passthrough", features=features, predicted_pnl=None)

        if pred < self.edge_floor:
            self.stats['rej_predicted_pnl'] += 1
            return AIDecision(False, f"ai_pnl<{self.edge_floor:.4f}(got {pred:.4f})",
                              features=features, predicted_pnl=pred)

        self.stats['passed'] += 1
        return AIDecision(True, "ai_pass", features=features, predicted_pnl=pred)

    def status(self) -> Dict[str, Any]:
        out = dict(self.stats)
        out['edge_floor'] = self.edge_floor
        if self.ai_layer is not None:
            out['ai'] = self.ai_layer.status()
        return out
