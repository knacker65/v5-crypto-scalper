import threading, time, logging, pandas as pd
from typing import Dict, Optional, Tuple

logger = logging.getLogger("V4OHLCVCache")
_TF_SECONDS = {"1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1d": 86400}

class OHLCVCache:
    def __init__(self, broker, default_limit=200, stale_seconds=2.0):
        self.broker = broker
        self.default_limit = default_limit
        self.stale_seconds = stale_seconds
        self._cache: Dict[Tuple[str, str], Tuple[pd.DataFrame, float, pd.Timestamp]] = {}
        self._lock = threading.RLock()
        self._worker_seen: Dict[Tuple[str, str, str], pd.Timestamp] = {}
        self._fetch_count = 0
        self._hit_count = 0

    def _fetch_now(self, symbol, timeframe, limit=None):
        lim = limit or self.default_limit
        try:
            df = self.broker.fetch_ohlcv(symbol, timeframe, limit=lim)
            if df is None or len(df) < 2: return None
            bar_sec = _TF_SECONDS.get(timeframe, 300)
            now_ts = time.time()
            cutoff = (int((now_ts - 10) // bar_sec) * bar_sec) * 1000
            df_closed = df[df.index.astype('int64') < cutoff].copy()
            self._fetch_count += 1
            return df_closed
        except Exception as e:
            logger.debug(f"[CACHE] Fetch {symbol}: {e}")
            return None

    def get_closed(self, symbol, timeframe, limit=None, force_refresh=False):
        key = (symbol, timeframe)
        now = time.time()
        with self._lock:
            cached = self._cache.get(key)
            if cached and not force_refresh:
                df_c, ts_fetch, _ = cached
                if (now - ts_fetch) < self.stale_seconds:
                    self._hit_count += 1
                    return df_c.copy()
        df_new = self._fetch_now(symbol, timeframe, limit)
        if df_new is None or len(df_new) == 0: return None
        last_bar_ts = df_new.index[-1]
        with self._lock:
            self._cache[key] = (df_new, now, last_bar_ts)
        return df_new.copy()

    def has_new_closed_bar(self, worker_id, symbol, timeframe):
        df = self.get_closed(symbol, timeframe)
        if df is None or len(df) == 0: return False, None
        last_closed_ts = df.index[-1]
        seen_key = (worker_id, symbol, timeframe)
        with self._lock:
            if self._worker_seen.get(seen_key) == last_closed_ts: return False, None
            self._worker_seen[seen_key] = last_closed_ts
            return True, df

    def reset_worker(self, worker_id):
        with self._lock:
            self._worker_seen = {k: v for k, v in self._worker_seen.items() if k[0] != worker_id}