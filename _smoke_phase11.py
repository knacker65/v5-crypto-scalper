"""Smoke test for Phase 1.1 — Breakout dual-path retest state machine.

NOT a unit test. Hand-crafted synthetic fixtures verify:
  Scenario A: squeeze->release with sufficient prior-squeeze duration fires Path A immediately.
  Scenario B: direct break does NOT fire on the break bar, but DOES fire on a valid retest.
  Scenario C: pure downtrend never fires.

Gates (adx_min, vol_mult) are relaxed so the test isolates the new state-machine logic.
"""
import numpy as np
import pandas as pd
from breakout_strategy import BreakoutStrategy


def make_bar_df(closes, opens=None, highs=None, lows=None, volumes=None):
    n = len(closes)
    closes = np.asarray(closes, dtype=float)
    opens = np.asarray(opens, dtype=float) if opens is not None else np.r_[closes[0], closes[:-1]]
    highs = np.asarray(highs, dtype=float) if highs is not None else closes + 0.05
    lows = np.asarray(lows, dtype=float) if lows is not None else closes - 0.05
    volumes = np.asarray(volumes, dtype=float) if volumes is not None else np.full(n, 100.0)
    idx = pd.date_range("2025-01-01", periods=n, freq="5min")
    return pd.DataFrame(
        {"open": opens, "high": highs, "low": lows, "close": closes, "volume": volumes},
        index=idx,
    )


def feed_bars(strategy, df, symbol="TEST/USDT", start=50):
    """Iterate bar-by-bar (mimicking real-time playback). Returns list of (bar_idx, signal_or_None)."""
    out = []
    for i in range(start, len(df) + 1):
        sig = strategy.generate_signal(df.iloc[:i], symbol)
        out.append((i - 1, sig))
    return out


def scenario_a_squeeze_release():
    """70 squeeze-prone bars (tight close, moderate H-L) -> dramatic release bar.

    Squeeze condition: bb_upper - bb_lower < kc_upper - kc_lower
                     ≡ 4 * std(close) < 3 * ATR    (period=20, bb_std=2, kc_mult=1.5)
                     ≡ std/ATR < 0.75
    With close noise std≈0.03 and H-L≈0.4 (so ATR≈0.4), std/ATR≈0.075 << 0.75 ⇒ squeeze.
    Release bar needs a close jump big enough to push BB outside KC AND price above upper_bb.
    """
    rng = np.random.default_rng(0)
    prime_n = 70

    # All priming = tight cluster around 100 (creates and maintains squeeze)
    prime_close = 100 + rng.normal(0, 0.03, prime_n)
    prime_high = prime_close + rng.uniform(0.15, 0.25, prime_n)
    prime_low = prime_close - rng.uniform(0.15, 0.25, prime_n)

    # Release: 3 bars of strong upward push to exit squeeze decisively
    release_close = np.array([103.0, 103.5, 104.0])
    release_high = release_close + 0.3
    release_low = release_close - 0.1  # bullish bars (low ≈ close - small)

    closes = np.r_[prime_close, release_close]
    highs = np.r_[prime_high, release_high]
    lows = np.r_[prime_low, release_low]
    opens = np.r_[closes[0], closes[:-1]]
    volumes = np.r_[np.full(prime_n, 100.0), np.full(3, 400.0)]
    return make_bar_df(closes, opens, highs, lows, volumes), prime_n  # release_bar_idx


def scenario_b_direct_break_retest():
    """50 prime bars mild uptrend (no compression) -> 1 sharp break -> 1 pullback bar -> 1 retest bar."""
    rng = np.random.default_rng(1)
    prime_n = 50
    prime_close = 95 + np.cumsum(rng.normal(0.10, 0.2, prime_n))  # steady uptrend, no tight cluster
    prime_high = prime_close + rng.uniform(0.15, 0.35, prime_n)
    prime_low = prime_close - rng.uniform(0.15, 0.35, prime_n)

    last = prime_close[-1]
    # Break bar — must clear upper_bb * 1.002. Push price up significantly.
    break_close = last + 1.5
    break_high = break_close + 0.3
    break_low = last + 0.2  # bar opens around prior close, doesn't dip much

    # Retest bar — pull back into [break_close*0.998, *1.002] band (we treat ub as breakout level
    # in the strategy, but since we don't know ub from outside, we approximate by pulling
    # close back to just above prior_last); the strategy stores ub as breakout_price.
    # Actually the strategy stores `ub` (upper_bb at break bar) as `pending['price']`.
    # For this test we just observe whether path_b fires when a pullback + bullish close happens.
    retest_open = break_close - 0.2
    retest_low = break_close - 0.6  # dips down — should touch retest band depending on ub
    retest_close = break_close - 0.05  # closes near break level, bullish (>open)
    retest_high = retest_close + 0.1

    closes = np.r_[prime_close, break_close, retest_close]
    highs = np.r_[prime_high, break_high, retest_high]
    lows = np.r_[prime_low, break_low, retest_low]
    opens = np.r_[closes[0], closes[:-1]]
    opens[-1] = retest_open  # override the auto-generated open for the retest bar
    volumes = np.r_[np.full(prime_n, 100.0), 350.0, 250.0]
    return make_bar_df(closes, opens, highs, lows, volumes), prime_n, prime_n + 1


def scenario_c_downtrend():
    """70 bars of steady decline."""
    rng = np.random.default_rng(2)
    n = 70
    close = 100 - np.cumsum(rng.normal(0.15, 0.2, n))
    return make_bar_df(close, volumes=np.full(n, 100.0)), None


def run():
    # Relax gates so state-machine logic is isolated.
    common = dict(adx_min=0.0, volume_multiplier=0.0, min_squeeze_bars=6,
                  retest_window_bars=4, retest_tolerance=0.005, break_buffer=0.002)
    # adx_slope > 0 gate is still active — synthetic uptrends will satisfy it.

    print("=" * 60)
    print("SCENARIO A: squeeze -> release (expect Path A fires on release)")
    df_a, release_idx = scenario_a_squeeze_release()
    sa = BreakoutStrategy(**common)
    results_a = feed_bars(sa, df_a)
    fired_a = [(i, s) for i, s in results_a if s is not None]
    print(f"  total bars fed: {len(results_a)}, signals fired: {len(fired_a)}")
    for i, s in fired_a:
        print(f"  bar {i}: path={s.metadata.get('path')}, strength={s.strength:.3f}, "
              f"adx_slope={s.metadata.get('adx_slope'):.3f}, sq_bars={s.metadata.get('squeeze_bars_prior')}")
    a_ok = any(s.metadata.get('path') == 'squeeze_release' for _, s in fired_a)
    print(f"  PASS (Path A fired)" if a_ok else f"  FAIL (Path A never fired)")

    print()
    print("=" * 60)
    print("SCENARIO B: direct break -> retest (expect None on break bar, Signal on retest bar)")
    df_b, break_idx, retest_idx = scenario_b_direct_break_retest()
    sb = BreakoutStrategy(**common)
    results_b = feed_bars(sb, df_b)
    sig_at_break = next((s for i, s in results_b if i == break_idx), None)
    sig_at_retest = next((s for i, s in results_b if i == retest_idx), None)
    print(f"  bar {break_idx} (break)  signal: {'<Signal>' if sig_at_break else 'None'}")
    print(f"  bar {retest_idx} (retest) signal: {'<Signal>' if sig_at_retest else 'None'}")
    if sig_at_retest:
        print(f"    retest path={sig_at_retest.metadata.get('path')}, "
              f"strength={sig_at_retest.strength:.3f}")
    # Path B expectation: break_bar should be None (pending stored), retest_bar should fire
    b_ok = (sig_at_break is None) and (sig_at_retest is not None) and \
           sig_at_retest.metadata.get('path') == 'retest'
    print(f"  PASS (no fire on break, fire on retest)" if b_ok else "  FAIL")
    # Also inspect pending state to confirm it was stored then resolved
    print(f"  pending state after run: {sb._pending_retest}  (empty = resolved or expired)")

    print()
    print("=" * 60)
    print("SCENARIO C: pure downtrend (expect zero signals)")
    df_c, _ = scenario_c_downtrend()
    sc = BreakoutStrategy(**common)
    results_c = feed_bars(sc, df_c)
    fired_c = [s for _, s in results_c if s is not None]
    print(f"  total bars fed: {len(results_c)}, signals fired: {len(fired_c)}")
    c_ok = len(fired_c) == 0
    print(f"  PASS (no signals)" if c_ok else f"  FAIL (got {len(fired_c)} signals)")

    print()
    print("=" * 60)
    print(f"SUMMARY: A={'OK' if a_ok else 'X'}  B={'OK' if b_ok else 'X'}  C={'OK' if c_ok else 'X'}")
    return a_ok, b_ok, c_ok


if __name__ == "__main__":
    a, b, c = run()
    raise SystemExit(0 if (a and b and c) else 1)
