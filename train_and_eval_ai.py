"""train_and_eval_ai.py — Train the AI meta-labeler on backtest data, then re-run.

The acid test for Phase 2.4: given that the underlying strategies show ~-0.2%
per-trade gross edge (i.e. roughly zero alpha after fees), can the AI gate learn
to predict the ~25% of signals that actually win and reject the rest?

Pipeline:
  1. Pass 1 — walk 90 days of cached OHLCV. For every signal (executed AND
     shadow-rejected), capture the 22-dim feature vector + the realised PnL
     (forward-walked to TP/SL/EOF). Result: a labelled dataset of N samples.
  2. Train — fit StandardScaler -> GradientBoostingRegressor on the dataset.
     Hold out the last 20% chronologically for validation.
  3. Pass 2 — replay the same bars with the trained AI gate active. The gate
     rejects any signal whose predicted PnL is below the edge floor.
  4. Compare — print pre/post AI PnL, win-rate, trade count.

A POSITIVE outcome means the AI gate is a real source of alpha — V5.0's
architecture is doing what it was designed for.
A NEUTRAL outcome (AI rejects everything or admits everything) means the
features don't carry discriminating information against this signal distribution.

Usage:
    python train_and_eval_ai.py --days 90               # default 10 symbols
    python train_and_eval_ai.py --days 30 --symbols BTC/USDT,ETH/USDT
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

# Standard paper-mode boot.
os.environ.setdefault('BINANCE_TEST_API_KEY', '')
os.environ.setdefault('BINANCE_TEST_SECRET', '')
import config
config.FORCE_PAPER = True
config.ENABLE_TELEGRAM = False

logging.basicConfig(level=logging.WARNING, format='%(message)s')
logger = logging.getLogger("train_eval_ai")
logger.setLevel(logging.INFO)
for n in ['V4Strategy.Breakout', 'V4Strategy.Momentum', 'V4Strategy.MR',
           'V4Strategy.SR', 'V4Broker', 'V4Risk', 'V4AI', 'V4OHLCVCache',
           'V4MasterCoordinator', 'V4CapitalAllocator']:
    logging.getLogger(n).setLevel(logging.ERROR)

from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

from strategy_base import Signal, SignalDirection
from strategy_bot import HardMathFloor
from fees import net_pnl_usdt, effective_fee
from backtest_vectorized import (
    build_feature_pack, FeaturePack,
    mr_signal, momentum_signal, breakout_signal, sr_signal,
    Config as RunCfg, VecRunner,
)


DATA_DIR = "backtest_data"
TRAINING_PKL = "ai_training_samples.pkl"
TRAINED_MODEL_PKL = "ai_trained_from_backtest.pkl"


@dataclass
class Sample:
    """One labelled training sample."""
    timestamp: pd.Timestamp
    symbol: str
    strategy: str
    features: np.ndarray
    realised_pnl_pct: float
    executed: bool          # True if Math Floor passed, False if shadow
    reason: str = ""        # rejection reason if shadow
    exit_reason: str = ""   # TP1/TP2/SL/EOF for executed


# ---------------------------------------------------------------------------
# Feature extraction from FeaturePack at a specific row index.
# ---------------------------------------------------------------------------

_REGIME_MAP = {'mean_reversion': 0, 'trending_up': 1, 'trending_down': 2,
                'high_volatility': 3, 'low_volatility': 4, 'neutral': 5}


def extract_features_at(fp: FeaturePack, i: int, signal_strength: float,
                          regime: str = 'neutral',
                          btc_close: Optional[pd.Series] = None) -> Optional[np.ndarray]:
    """Build the 22-feature vector at row i using precomputed FeaturePack.
    Same order as ai_layer.FEATURE_NAMES — must stay in sync.
    """
    try:
        if i < 30: return None
        c, h, l, v = fp.df['close'], fp.df['high'], fp.df['low'], fp.df['volume']

        rsi = float(fp.rsi14.iloc[i]) if not pd.isna(fp.rsi14.iloc[i]) else 50.0
        vol_ratio_20 = float(fp.vol_ratio_20.iloc[i]) if not pd.isna(fp.vol_ratio_20.iloc[i]) else 1.0
        ewm_vol = float(fp.vol_ewm10.iloc[i]) if not pd.isna(fp.vol_ewm10.iloc[i]) else 1.0
        vol_ewm_ratio = float(v.iloc[i] / max(1e-10, ewm_vol))
        spread_pct = float(fp.spread_pct.iloc[i]) if not pd.isna(fp.spread_pct.iloc[i]) else 0.0
        # hl_spread_norm = (h-l)/c at i vs rolling 20-bar mean
        if i >= 20:
            spread_window_mean = float(fp.spread_pct.iloc[i-20:i].mean())
            hl_spread = spread_pct / max(1e-10, spread_window_mean) if spread_window_mean > 0 else 1.0
        else:
            hl_spread = 1.0

        # Lagged returns
        def _ret(lag):
            if i < lag: return 0.0
            v = (float(c.iloc[i]) / float(c.iloc[i-lag])) - 1.0
            return 0.0 if not np.isfinite(v) else v

        atr_pct = float(fp.atr_pct_50.iloc[i]) * 100 if not pd.isna(fp.atr_pct_50.iloc[i]) else 50.0
        adx = float(fp.adx14.iloc[i]) if not pd.isna(fp.adx14.iloc[i]) else 20.0
        if i >= 3 and not pd.isna(fp.adx14.iloc[i-3]):
            adx_slope = float(fp.adx14.iloc[i]) - float(fp.adx14.iloc[i-3])
        else:
            adx_slope = 0.0
        # EMA alignment
        if i >= 1 and not pd.isna(fp.ema9.iloc[i]) and not pd.isna(fp.ema21.iloc[i]):
            if fp.ema9.iloc[i] > fp.ema21.iloc[i] and fp.ema21.iloc[i] > fp.ema21.iloc[i-1]: ema_align = 1
            elif fp.ema9.iloc[i] < fp.ema21.iloc[i] and fp.ema21.iloc[i] < fp.ema21.iloc[i-1]: ema_align = -1
            else: ema_align = 0
        else:
            ema_align = 0
        # BB position (between lower and upper, [0,1])
        upper = fp.bb_upper_2.iloc[i]; lower = fp.bb_lower_2.iloc[i]
        if not pd.isna(upper) and not pd.isna(lower) and upper != lower:
            bb_pos = float((c.iloc[i] - lower) / (upper - lower))
        else:
            bb_pos = 0.5
        # BB width percentile over last 100 bars
        if i >= 100:
            widths = (fp.bb_upper_2.iloc[i-100:i] - fp.bb_lower_2.iloc[i-100:i]) / (fp.bb_mid_2.iloc[i-100:i] + 1e-10)
            cur_w = (upper - lower) / (fp.bb_mid_2.iloc[i] + 1e-10) if not pd.isna(upper) else 0.0
            bb_width_pct = float((widths.dropna() <= cur_w).mean() * 100)
        else:
            bb_width_pct = 50.0
        stoch_k = float(fp.stoch_k.iloc[i]) if not pd.isna(fp.stoch_k.iloc[i]) else 50.0
        macd_hist = float(fp.macd_hist.iloc[i]) if not pd.isna(fp.macd_hist.iloc[i]) else 0.0
        if i >= 2 and not pd.isna(fp.macd_hist.iloc[i-1]) and not pd.isna(fp.macd_hist.iloc[i-2]):
            macd_acc = float(fp.macd_hist.iloc[i]) - 2 * float(fp.macd_hist.iloc[i-1]) + float(fp.macd_hist.iloc[i-2])
        else:
            macd_acc = 0.0
        # vwap_dist in ATR units
        vw = fp.vwap_50.iloc[i]; at = fp.atr14.iloc[i]
        if not pd.isna(vw) and not pd.isna(at) and at > 0:
            vwap_dist = float((vw - c.iloc[i]) / at)
        else:
            vwap_dist = 0.0
        # Lead-lag with BTC
        leadlag = 0.0
        if btc_close is not None and i >= 21:
            try:
                idx = fp.df.index[i]
                if idx in btc_close.index:
                    btc_i = btc_close.index.get_loc(idx)
                    if btc_i >= 21:
                        btc_ret = btc_close.iloc[btc_i-21:btc_i].pct_change().shift(1).iloc[-20:]
                        asset_ret = c.iloc[i-21:i].pct_change().iloc[-20:]
                        cc = btc_ret.corr(asset_ret)
                        leadlag = 0.0 if pd.isna(cc) else float(cc)
            except Exception:
                leadlag = 0.0
        regime_id = float(_REGIME_MAP.get(regime, 5))

        row = [
            float(signal_strength), rsi,
            vol_ratio_20, vol_ewm_ratio,
            hl_spread, spread_pct,
            _ret(1), _ret(3), _ret(5), _ret(10),
            atr_pct, adx, adx_slope,
            float(ema_align), bb_pos, bb_width_pct,
            stoch_k, macd_hist, macd_acc,
            vwap_dist, leadlag, regime_id,
        ]
        arr = np.array(row, dtype=float).reshape(1, -1)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1e6, neginf=-1e6)
        return arr
    except Exception as e:
        logger.debug(f"feature extract @ {i}: {e}")
        return None


# ---------------------------------------------------------------------------
# Forward-walk PnL resolver: given a signal at bar i, walk forward and
# determine when TP/SL is hit. Returns the realised PnL %.
# ---------------------------------------------------------------------------

def resolve_outcome(fp: FeaturePack, signal_i: int, entry: float, sl: float, tp: float,
                     max_bars: int = 288) -> Tuple[float, str]:
    """Walk forward from signal_i+1 up to max_bars looking for SL/TP hit.
    Returns (realised_pnl_pct, exit_reason).
    """
    h = fp.df['high']; l = fp.df['low']; c = fp.df['close']
    n = len(fp.df)
    end_i = min(signal_i + max_bars + 1, n)
    for j in range(signal_i + 1, end_i):
        if l.iloc[j] <= sl:
            return (sl - entry) / entry, "SL"
        if h.iloc[j] >= tp:
            return (tp - entry) / entry, "TP"
    # Timeout — mark to last close
    last_close = float(c.iloc[end_i - 1])
    return (last_close - entry) / entry, "TIMEOUT"


# ---------------------------------------------------------------------------
# Pass 1: capture every signal + label.
# ---------------------------------------------------------------------------

def pass1_capture(packs: Dict[str, FeaturePack], common_idx: pd.DatetimeIndex,
                   floor: HardMathFloor, btc_close: Optional[pd.Series]) -> List[Sample]:
    """Walk every bar, every strategy. For each signal, capture features
    + forward-walked realised PnL, regardless of whether it would have been executed.
    """
    samples: List[Sample] = []
    breakout_state: Dict[str, Dict] = {sym: {} for sym in packs}

    total = len(common_idx)
    t0 = time.time()
    for k, ts in enumerate(common_idx):
        if k < 50: continue
        for sym, pack in packs.items():
            # Find row index in this symbol's df (handles symbols that don't span every common ts)
            try:
                i = int(pack.df.index.get_loc(ts))
            except KeyError:
                continue

            strategies = [
                ('MeanReversion', mr_signal(pack, i)),
                ('Momentum', momentum_signal(pack, i)),
                ('Breakout', breakout_signal(pack, i, breakout_state[sym])),
                ('SupportResistance', sr_signal(pack, i)),
            ]
            spread = float(pack.spread_pct.iloc[i]) if not pd.isna(pack.spread_pct.iloc[i]) else 0.0

            for strat_name, sig in strategies:
                if sig is None: continue
                # Always extract features (training data needs them regardless of execution)
                feats = extract_features_at(pack, i, sig.strength, btc_close=btc_close)
                if feats is None: continue
                # Math Floor: executed or shadow
                sig.symbol = sym
                passed, reason = floor.check(sig, spread)
                # Always forward-walk to get the realised outcome (this is the LABEL)
                realised, exit_reason = resolve_outcome(pack, i, sig.entry_price, sig.stop_loss, sig.take_profit)
                samples.append(Sample(
                    timestamp=ts, symbol=sym, strategy=strat_name,
                    features=feats.ravel(),
                    realised_pnl_pct=realised,
                    executed=passed, reason=reason if not passed else "ok",
                    exit_reason=exit_reason,
                ))

        if k and k % 5000 == 0:
            el = time.time() - t0
            logger.info(f"  pass1 bar {k}/{total}  elapsed={el:.0f}s  samples={len(samples)}")
    logger.info(f"  pass1 done in {time.time()-t0:.0f}s, {len(samples)} samples captured")
    return samples


# ---------------------------------------------------------------------------
# Train: fit scaler + regressor + anomaly model on the samples.
# ---------------------------------------------------------------------------

def train_ai(samples: List[Sample], train_until_ts: Optional[pd.Timestamp] = None) -> Tuple[Any, Any, Any, Dict]:
    """Fit on samples whose timestamp is <= train_until_ts (chronological split).

    If train_until_ts is None, falls back to the legacy 80/20 in-sample split.
    Returns (model, scaler, anomaly, metrics_dict).
    """
    if len(samples) < 100:
        raise RuntimeError(f"need >= 100 samples to train, got {len(samples)}")
    samples_sorted = sorted(samples, key=lambda s: s.timestamp)
    X = np.array([s.features for s in samples_sorted], dtype=float)
    y = np.array([s.realised_pnl_pct for s in samples_sorted], dtype=float)
    ts = np.array([s.timestamp for s in samples_sorted])
    n = len(X)
    if train_until_ts is not None:
        mask = ts <= train_until_ts
        n_train = int(mask.sum())
        if n_train < 100:
            raise RuntimeError(f"only {n_train} training samples before cutoff — increase data window")
        X_tr, X_ho = X[mask], X[~mask]
        y_tr, y_ho = y[mask], y[~mask]
    else:
        n_train = int(n * 0.80)
        X_tr, X_ho = X[:n_train], X[n_train:]
        y_tr, y_ho = y[:n_train], y[n_train:]

    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_ho_s = scaler.transform(X_ho)

    model = GradientBoostingRegressor(
        n_estimators=300, max_depth=3, learning_rate=0.05,
        subsample=0.9, random_state=42,
    )
    model.fit(X_tr_s, y_tr)
    train_pred = model.predict(X_tr_s)
    ho_pred = model.predict(X_ho_s)
    train_mae = mean_absolute_error(y_tr, train_pred)
    ho_mae = mean_absolute_error(y_ho, ho_pred)

    # Correlation between predicted and actual on holdout — the real signal of AI value
    if np.std(ho_pred) > 1e-10 and np.std(y_ho) > 1e-10:
        ho_corr = float(np.corrcoef(ho_pred, y_ho)[0, 1])
    else:
        ho_corr = 0.0

    # Top-quartile precision: of the trades the AI predicts in the top 25% by predicted PnL,
    # what fraction actually realised positive PnL?
    if len(ho_pred) >= 20:
        threshold = np.percentile(ho_pred, 75)
        top_mask = ho_pred >= threshold
        top_win_rate = float((y_ho[top_mask] > 0).mean() * 100) if top_mask.sum() > 0 else 0.0
        top_avg_pnl = float(y_ho[top_mask].mean() * 100) if top_mask.sum() > 0 else 0.0
        baseline_wr = float((y_ho > 0).mean() * 100)
    else:
        top_win_rate = baseline_wr = top_avg_pnl = 0.0

    anomaly = IsolationForest(contamination=0.05, random_state=42).fit(X_tr_s)

    metrics = {
        'n_samples': n,
        'n_train': n_train,
        'n_holdout': len(X_ho),
        'train_mae': float(train_mae),
        'holdout_mae': float(ho_mae),
        'holdout_corr': ho_corr,
        'top25_predicted_winrate_pct': top_win_rate,
        'top25_predicted_avg_pnl_pct': top_avg_pnl,
        'baseline_winrate_pct': baseline_wr,
        'baseline_avg_pnl_pct': float(y_ho.mean() * 100),
    }
    return model, scaler, anomaly, metrics


# ---------------------------------------------------------------------------
# Pass 2: replay with AI gate active.
# ---------------------------------------------------------------------------

def pass2_with_ai(packs: Dict[str, FeaturePack], common_idx: pd.DatetimeIndex,
                   floor: HardMathFloor, model, scaler, anomaly,
                   edge_floor: float, btc_close: Optional[pd.Series]) -> Dict:
    """Run the same backtest but with the AI gate active. Returns the report dict."""
    cfg = RunCfg(name="ai_gated", max_spread_pct=floor.max_spread)
    runner = VecRunner(packs, cfg)
    # Patch in AI evaluation. Since VecRunner uses _try_open which only checks
    # Math Floor + allocator, we wrap _try_open here.
    orig_try_open = runner._try_open

    ai_stats = {'evaluated': 0, 'rejected_by_ai': 0, 'passed_ai': 0,
                'rejected_anomaly': 0, 'predicted_pnl_sum': 0.0}

    def gated_try_open(strategy, symbol, sig, i):
        ai_stats['evaluated'] += 1
        pack = packs[symbol]
        feats = extract_features_at(pack, i, sig.strength, btc_close=btc_close)
        if feats is not None:
            try:
                X = scaler.transform(feats)
                # anomaly check
                if int(anomaly.predict(X)[0]) == -1:
                    ai_stats['rejected_anomaly'] += 1
                    return False
                pred = float(model.predict(X)[0])
                ai_stats['predicted_pnl_sum'] += pred
                if pred < edge_floor:
                    ai_stats['rejected_by_ai'] += 1
                    return False
            except Exception:
                pass
        ai_stats['passed_ai'] += 1
        return orig_try_open(strategy, symbol, sig, i)

    runner._try_open = gated_try_open
    runner.run(common_idx)
    rep = runner.report()
    rep['ai_stats'] = ai_stats
    return rep


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--days', type=int, default=90)
    p.add_argument('--timeframe', type=str, default='5m', choices=['5m', '1h', '4h'])
    p.add_argument('--symbols', type=str, default=None)
    p.add_argument('--edge-floor', type=float, default=0.002,
                    help="AI rejects signals with predicted PnL below this fraction (default 0.002 = 0.20%%)")
    p.add_argument('--max-spread', type=float, default=None,
                    help="Override HardMathFloor max_spread_pct. Default 0.0015 for 5m, scaled for 1h/4h.")
    p.add_argument('--reuse-samples', action='store_true',
                    help="Skip pass1 if samples pickle exists")
    args = p.parse_args()

    syms = args.symbols.split(',') if args.symbols else config.SYMBOLS
    dfs: Dict[str, pd.DataFrame] = {}
    for sym in syms:
        path = os.path.join(DATA_DIR, f"{sym.replace('/', '_')}_{args.timeframe}.pkl")
        if not os.path.exists(path): continue
        df = pd.read_pickle(path)
        cutoff = df.index.max() - pd.Timedelta(days=args.days)
        df = df[df.index >= cutoff]
        if len(df) >= 100: dfs[sym] = df
    if not dfs:
        print(f"No {args.timeframe} data. Run `python backtest.py --timeframe {args.timeframe} --days N` first.")
        return

    # Drop symbols whose history is < 80% of the longest — same fix as backtest_vectorized.
    if len(dfs) > 1:
        max_len = max(len(d) for d in dfs.values())
        truncated = [s for s, d in dfs.items() if len(d) < max_len * 0.80]
        if truncated:
            print(f"  dropping truncated symbols: {truncated}")
            for s in truncated: del dfs[s]

    # TF-appropriate Math Floor spread. 0.15% is calibrated for 5m bars; 1h/4h bars
    # have much wider natural intra-bar ranges.
    spread_default = {'5m': 0.0015, '1h': 0.005, '4h': 0.025}.get(args.timeframe, 0.0015)
    spread = args.max_spread if args.max_spread is not None else spread_default

    print(f"[AI EVAL] {args.days} days @ {args.timeframe}, {len(dfs)} symbols, max_spread={spread}")
    print("[1/3] Building feature packs...")
    t0 = time.time()
    packs = {sym: build_feature_pack(df) for sym, df in dfs.items()}
    print(f"  done in {time.time()-t0:.1f}s")
    btc_close = packs['BTC/USDT'].df['close'] if 'BTC/USDT' in packs else None
    common_idx = None
    for p in packs.values():
        common_idx = p.df.index if common_idx is None else common_idx.intersection(p.df.index)
    common_idx = common_idx.sort_values()

    floor = HardMathFloor(max_spread_pct=spread)

    print(f"\n[2/3] Pass 1 — capture (features, realised_pnl) for every signal...")
    if args.reuse_samples and os.path.exists(TRAINING_PKL):
        with open(TRAINING_PKL, 'rb') as f:
            samples = pickle.load(f)
        print(f"  reused {len(samples)} samples from {TRAINING_PKL}")
    else:
        samples = pass1_capture(packs, common_idx, floor, btc_close)
        with open(TRAINING_PKL, 'wb') as f:
            pickle.dump(samples, f)
        print(f"  saved {len(samples)} samples -> {TRAINING_PKL}")

    # Summary stats on the captured dataset
    if samples:
        pnls = np.array([s.realised_pnl_pct for s in samples])
        exec_pnls = np.array([s.realised_pnl_pct for s in samples if s.executed])
        shadow_pnls = np.array([s.realised_pnl_pct for s in samples if not s.executed])
        print(f"  total signals: {len(samples)}")
        if len(exec_pnls):
            print(f"  executed (floor-passed): {len(exec_pnls)}, avg={exec_pnls.mean()*100:+.3f}%, "
                  f"win={(exec_pnls>0).mean()*100:.1f}%")
        else:
            print(f"  executed (floor-passed): 0 — Math Floor too tight for this TF/data")
        if len(shadow_pnls):
            print(f"  shadow (floor-rejected): {len(shadow_pnls)}, avg={shadow_pnls.mean()*100:+.3f}%, "
                  f"win={(shadow_pnls>0).mean()*100:.1f}%")

    # ---- Walk-forward split: train on first 70% of common_idx, test on last 30% ----
    split_i = int(len(common_idx) * 0.70)
    train_until_ts = common_idx[split_i - 1]
    test_idx = common_idx[split_i:]
    print(f"\n  Walk-forward split:")
    print(f"    train: bars 0..{split_i-1}  (up to {train_until_ts})")
    print(f"    test:  bars {split_i}..{len(common_idx)-1}  ({len(test_idx)} bars unseen by model)")

    print(f"\n  Training AI on samples up to {train_until_ts}...")
    model, scaler, anomaly, train_metrics = train_ai(samples, train_until_ts=train_until_ts)
    print(f"  n_train={train_metrics['n_train']}  n_holdout={train_metrics['n_holdout']}")
    print(f"  train_mae={train_metrics['train_mae']:.5f}  holdout_mae={train_metrics['holdout_mae']:.5f}")
    print(f"  holdout corr(pred, actual) = {train_metrics['holdout_corr']:+.3f}   <-- key alpha indicator")
    print(f"  baseline holdout: WR={train_metrics['baseline_winrate_pct']:.1f}%  "
          f"avg_pnl={train_metrics['baseline_avg_pnl_pct']:+.3f}%")
    print(f"  AI top-25%-predicted: WR={train_metrics['top25_predicted_winrate_pct']:.1f}%  "
          f"avg_pnl={train_metrics['top25_predicted_avg_pnl_pct']:+.3f}%")

    with open(TRAINED_MODEL_PKL, 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler, 'anomaly': anomaly,
                      'metrics': train_metrics, 'train_until_ts': train_until_ts}, f)
    print(f"  model saved -> {TRAINED_MODEL_PKL}")

    # ---- Pass 2A: no-AI baseline on the test window only ----
    print(f"\n[3a/3] Baseline on the test window only (no AI gate)...")
    baseline_cfg = RunCfg(name="baseline_test_window", max_spread_pct=spread)
    baseline_runner = VecRunner(packs, baseline_cfg)
    baseline_runner.run(test_idx)
    baseline_rep = baseline_runner.report()
    print(f"  baseline: pnl={baseline_rep['pnl_pct']:+.2f}%  trades="
          f"{sum(s['opened'] for s in baseline_rep['per_strategy'].values())}")

    # ---- Pass 2B: AI-gated on the same test window ----
    print(f"\n[3b/3] AI-gated on the test window only (edge_floor={args.edge_floor})...")
    rep = pass2_with_ai(packs, test_idx, floor, model, scaler, anomaly, args.edge_floor, btc_close)
    print(f"  AI-gated: pnl={rep['pnl_pct']:+.2f}%  trades="
          f"{sum(s['opened'] for s in rep['per_strategy'].values())}")
    print(f"  AI stats: {rep['ai_stats']}")

    # ---- Honest comparison on identical out-of-sample window ----
    print(f"\n=== HONEST WALK-FORWARD COMPARISON (test window only, AI never saw it) ===")
    print(f"  Baseline (no AI):  pnl={baseline_rep['pnl_pct']:+.2f}%  "
          f"trades={sum(s['opened'] for s in baseline_rep['per_strategy'].values()):4d}  "
          f"dd={baseline_rep['max_dd_pct']:.1f}%")
    print(f"  AI-gated:          pnl={rep['pnl_pct']:+.2f}%  "
          f"trades={sum(s['opened'] for s in rep['per_strategy'].values()):4d}  "
          f"dd={rep['max_dd_pct']:.1f}%")
    print()
    print(f"  per-strategy breakdown (AI-gated on test window):")
    for name, s in rep['per_strategy'].items():
        bs = baseline_rep['per_strategy'][name]
        print(f"    {name:18s}  baseline: {bs['opened']:4d}t {bs['win_rate_pct']:5.1f}%wr ${bs['net_pnl']:+7.2f}   "
              f"AI: {s['opened']:4d}t {s['win_rate_pct']:5.1f}%wr ${s['net_pnl']:+7.2f}")


if __name__ == "__main__":
    main()
