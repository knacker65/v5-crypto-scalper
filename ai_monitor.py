"""ai_monitor.py — V5.0 AI observability layer.

Read-only health monitor over `AILayer`. Provides four distinct health checks
that map 1:1 to the four production tripwires from the Phase 5 directive:

  1. feature_drift  — fraction of feature row that is zero/NaN
  2. anomaly        — IsolationForest verdict for the current row
  3. decay          — current rolling MAE vs persisted baseline MAE
  4. inference_sla  — last predict latency vs <50ms SLA

Why separate from AILayer:
  - AILayer owns the model + scaler + training/inference logic.
  - AIMonitor owns interpretation of that state (thresholds, warn/critical levels).
  - Cleanly mockable in tests (the integration shakedown can pin AIMonitor outputs
    without touching the live AILayer state).
  - Telegram /ai and dashboard read a single health dict instead of poking
    AILayer internals.

The AIMonitor MUST NOT mutate AILayer — it reads `metrics`, `trade_buffer`,
`pnl_model`, `scaler` but never writes. The retrain trigger remains owned by
AILayer.should_retrain (called from log_trade_outcome).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

import numpy as np

try:
    from sklearn.metrics import mean_absolute_error
except Exception:  # pragma: no cover — sklearn is a hard dep but be safe
    def mean_absolute_error(y_true, y_pred):  # type: ignore
        return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))

if TYPE_CHECKING:
    from ai_layer import AILayer

logger = logging.getLogger("V4AIMonitor")


class AIMonitor:
    """Composite health checks over AILayer state.

    Read-only. All methods are side-effect-free (no model mutation, no DB writes,
    no log spam — logging is the caller's responsibility).
    """

    # Thresholds (kept in one place so callers don't drift apart).
    DRIFT_WARN_PCT: float = 30.0
    DECAY_MAE_RATIO: float = 1.15      # current_MAE / baseline_MAE > this -> decay
    INFERENCE_SLA_MS: float = 50.0

    def __init__(self, ai_layer: "AILayer"):
        self.ai_layer = ai_layer

    # ------------------------------------------------------------------
    # Per-signal checks (cheap; safe to call on every inference)
    # ------------------------------------------------------------------

    def feature_drift(self, features: Optional[np.ndarray]) -> Dict[str, Any]:
        """Status of the current feature row.

        status: 'unknown' if features is None, 'warn' if >DRIFT_WARN_PCT
        of the row is zero/NaN, else 'ok'.
        """
        if features is None:
            return {'status': 'unknown', 'pct': 100.0, 'threshold': self.DRIFT_WARN_PCT}
        try:
            pct = float(self.ai_layer.feature_drift_pct(features))
        except Exception:
            pct = 100.0
        return {
            'status': 'warn' if pct > self.DRIFT_WARN_PCT else 'ok',
            'pct': round(pct, 2),
            'threshold': self.DRIFT_WARN_PCT,
        }

    def anomaly(self, features: Optional[np.ndarray]) -> Dict[str, Any]:
        """IsolationForest verdict. Returns status='cold' if no anomaly model trained yet."""
        if features is None or self.ai_layer.anomaly_model is None:
            return {'status': 'cold', 'is_anomaly': False}
        try:
            verdict = bool(self.ai_layer.is_anomaly(features))
        except Exception:
            verdict = False
        return {'status': 'warn' if verdict else 'ok', 'is_anomaly': verdict}

    # ------------------------------------------------------------------
    # Periodic checks (run from the master tripwires loop, every N cycles)
    # ------------------------------------------------------------------

    def inference_sla(self) -> Dict[str, Any]:
        """Last-recorded inference latency vs <50ms SLA."""
        last_ms = float(self.ai_layer.metrics.last_predict_ms)
        return {
            'status': 'warn' if last_ms > self.INFERENCE_SLA_MS else 'ok',
            'last_ms': round(last_ms, 2),
            'threshold_ms': self.INFERENCE_SLA_MS,
        }

    def decay(self) -> Dict[str, Any]:
        """Compares current rolling MAE on the most recent N samples vs persisted baseline.

        Status semantics:
          'cold'       — no model trained or no baseline yet
          'warming'    — model exists but not enough fresh samples to compute current MAE
          'ok'         — ratio (current/baseline) <= DECAY_MAE_RATIO
          'decayed'    — ratio > DECAY_MAE_RATIO (retrain should fire on next log_trade_outcome)
          'unknown'    — computation failed for any reason
        """
        ai = self.ai_layer
        baseline = float(ai.metrics.baseline_mae)
        out: Dict[str, Any] = {
            'baseline_mae': round(baseline, 6),
            'current_mae': None,
            'ratio': None,
            'threshold': self.DECAY_MAE_RATIO,
        }
        if ai.pnl_model is None or baseline <= 0:
            out['status'] = 'cold'
            return out

        try:
            buf = list(ai.trade_buffer)
        except Exception:
            out['status'] = 'unknown'
            return out

        threshold = getattr(ai, 'retrain_count_threshold', 100)
        if len(buf) < threshold:
            out['status'] = 'warming'
            out['samples_until_check'] = threshold - len(buf)
            return out

        try:
            recent = buf[-threshold:]
            X = np.array([t.features for t in recent], dtype=float)
            y = np.array([t.realised_pnl_pct for t in recent], dtype=float)
            if ai.scaler is not None:
                X = ai.scaler.transform(X)
            preds = ai.pnl_model.predict(X)
            cur_mae = float(mean_absolute_error(y, preds))
            ratio = cur_mae / baseline if baseline > 0 else 1.0
            out['current_mae'] = round(cur_mae, 6)
            out['ratio'] = round(ratio, 3)
            out['status'] = 'decayed' if ratio > self.DECAY_MAE_RATIO else 'ok'
        except Exception as e:
            logger.debug(f"[AIMonitor] decay compute failed: {e}")
            out['status'] = 'unknown'
        return out

    # ------------------------------------------------------------------
    # Composite snapshot
    # ------------------------------------------------------------------

    def health_report(self) -> Dict[str, Any]:
        """Single-call health snapshot. Used by Telegram /ai + dashboard.

        Composite status is the worst-of any sub-check:
          - any 'warn' or 'decayed' -> 'warn'
          - any 'cold' (and no 'warn') -> 'cold'
          - else 'ok'
        """
        ai_status = self.ai_layer.status()
        decay = self.decay()
        sla = self.inference_sla()

        # Composite roll-up
        sub_statuses = [decay.get('status'), sla.get('status')]
        if 'warn' in sub_statuses or 'decayed' in sub_statuses:
            composite = 'warn'
        elif 'cold' in sub_statuses or not ai_status.get('model_warm'):
            composite = 'cold'
        else:
            composite = 'ok'

        return {
            'composite_status': composite,
            'model_warm': ai_status.get('model_warm', False),
            'buffer_size': ai_status.get('buffer_size', 0),
            'last_train_n': ai_status.get('last_train_n', 0),
            'retrain_count': ai_status.get('retrain_count', 0),
            'predict_failures': ai_status.get('predict_failures', 0),
            'decay': decay,
            'inference_sla': sla,
        }

    def format_summary(self, max_lines: int = 8) -> str:
        """One-screen human-readable summary for Telegram /ai output."""
        h = self.health_report()
        lines = [
            f"AI status: {h['composite_status'].upper()}  (model_warm={h['model_warm']})",
            f"buffer: {h['buffer_size']}  retrains: {h['retrain_count']}  failures: {h['predict_failures']}",
        ]
        d = h['decay']
        if d['status'] == 'cold':
            lines.append("decay: cold (no baseline yet)")
        elif d['status'] == 'warming':
            lines.append(f"decay: warming ({d.get('samples_until_check', 0)} samples until check)")
        else:
            cur = d.get('current_mae')
            cur_s = f"{cur:.5f}" if cur is not None else "n/a"
            lines.append(
                f"decay: {d['status']}  baseline={d['baseline_mae']:.5f}  current={cur_s}  "
                f"ratio={d.get('ratio', 'n/a')}/{d['threshold']}"
            )
        s = h['inference_sla']
        lines.append(f"inference: {s['status']}  {s['last_ms']:.1f}ms / {s['threshold_ms']:.0f}ms SLA")
        return "\n".join(lines[:max_lines])
