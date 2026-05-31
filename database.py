"""
database.py - V4 Datenbank
===========================
Eine Tabelle `trades` mit Indizes. Erweitert fuer V4-Metriken.
"""

import sqlite3
import threading
from datetime import datetime
from typing import List, Dict, Optional

from config import DB_FILE


class Database:
    """
    V4 Datenbank - zentrale SQLite-DB.

    Tabellen:
      - trades: Alle Trades (BUY/SELL) mit vollstaendigen Metriken
      - positions: Offene Positionen (persistiert ueber Restarts)
    """

    # Per-connection busy_timeout — applies to EVERY connection we open, not just
    # the one that ran the CREATE statements. Without this, the ShadowResolver
    # background thread can hit "database is locked" under contention.
    _BUSY_TIMEOUT_MS = 30000

    def __init__(self, db_file: str = DB_FILE):
        self.db_file = db_file
        # RLock so a thread that holds the lock can re-enter without deadlocking
        # (e.g. log_panic_event called from inside force_close_all -> _execute_exit -> on_exit).
        self.lock = threading.RLock()
        self._init_tables()

    def _connect(self):
        """Open a fresh SQLite connection with the V5.0 busy_timeout pragma applied.
        All Database methods should use this instead of sqlite3.connect directly.
        """
        conn = sqlite3.connect(self.db_file, timeout=30)
        try:
            conn.execute(f"PRAGMA busy_timeout={self._BUSY_TIMEOUT_MS}")
        except Exception:
            pass
        return conn

    def _init_tables(self) -> None:
        with self.lock:
            conn = self._connect()
            c = conn.cursor()
            # WAL mode: erlaubt gleichzeitiges Lesen waehrend Schreibens
            # (wichtig wenn mehrere Bots parallel laufen)
            try:
                c.execute("PRAGMA journal_mode=WAL")
                c.execute("PRAGMA synchronous=NORMAL")
                c.execute("PRAGMA busy_timeout=10000")
            except sqlite3.OperationalError:
                pass

            # Haupt-Tabelle: trades (erweitert fuer V4)
            c.execute('''
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    price REAL NOT NULL,
                    amount REAL NOT NULL,
                    quote_amount REAL NOT NULL,
                    profit_usdt REAL DEFAULT 0.0,
                    regime TEXT,
                    pnl_pct REAL,
                    position_size_usdt REAL,
                    timestamp TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Indizes fuer schnelle Queries
            c.execute('''
                CREATE INDEX IF NOT EXISTS idx_trades_symbol
                ON trades(symbol)
            ''')
            c.execute('''
                CREATE INDEX IF NOT EXISTS idx_trades_timestamp
                ON trades(timestamp)
            ''')
            c.execute('''
                CREATE INDEX IF NOT EXISTS idx_trades_side
                ON trades(side)
            ''')
            c.execute('''
                CREATE INDEX IF NOT EXISTS idx_trades_symbol_timestamp
                ON trades(symbol, timestamp)
            ''')

            # Offene Positionen
            c.execute('''
                CREATE TABLE IF NOT EXISTS positions (
                    symbol TEXT PRIMARY KEY,
                    buy_price REAL NOT NULL,
                    buy_spent REAL NOT NULL,
                    amount REAL NOT NULL,
                    opened_at TEXT NOT NULL,
                    regime_at_entry TEXT
                )
            ''')

            # Shadow signals — V5.0 unbiased training data.
            # Every rejected signal (Math Floor, AI gate, allocator denial, regime block)
            # lands here with full features. Background resolver fills the hypothetical
            # outcome by replaying cached OHLCV. AI training ingests resolved rows.
            c.execute('''
                CREATE TABLE IF NOT EXISTS shadow_signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    strategy TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    strength REAL,
                    entry_price REAL NOT NULL,
                    stop_loss REAL NOT NULL,
                    take_profit REAL NOT NULL,
                    rejection_reason TEXT NOT NULL,
                    features_json TEXT,
                    metadata_json TEXT,
                    regime TEXT,
                    resolved_at TEXT,
                    hypothetical_pnl_pct REAL,
                    outcome TEXT
                )
            ''')
            c.execute('CREATE INDEX IF NOT EXISTS idx_shadow_resolved ON shadow_signals(outcome)')
            c.execute('CREATE INDEX IF NOT EXISTS idx_shadow_reason ON shadow_signals(rejection_reason)')
            c.execute('CREATE INDEX IF NOT EXISTS idx_shadow_symbol_ts ON shadow_signals(symbol, timestamp)')

            # Panic events — audit log for /panic kill-switch activations.
            c.execute('''
                CREATE TABLE IF NOT EXISTS panic_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    reason TEXT,
                    positions_closed INTEGER,
                    realised_pnl REAL,
                    auto_resume_at TEXT
                )
            ''')

            conn.commit()
            conn.close()

    def add_trade(
        self,
        symbol: str,
        side: str,
        price: float,
        amount: float,
        quote_amount: float,
        profit_usdt: float = 0.0,
        regime: str = None,
        pnl_pct: float = None,
        position_size_usdt: float = None,
    ) -> None:
        """Fuegt einen Trade hinzu."""
        with self.lock:
            conn = self._connect()
            c = conn.cursor()
            c.execute('''
                INSERT INTO trades
                (symbol, side, price, amount, quote_amount, profit_usdt,
                 regime, pnl_pct, position_size_usdt, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                symbol, side, price, amount, quote_amount, profit_usdt,
                regime, pnl_pct, position_size_usdt,
                datetime.now().isoformat()
            ))
            conn.commit()
            conn.close()

    def save_position(
        self,
        symbol: str,
        buy_price: float,
        buy_spent: float,
        amount: float,
        regime_at_entry: str = None,
    ) -> None:
        """Speichert eine offene Position."""
        with self.lock:
            conn = self._connect()
            c = conn.cursor()
            c.execute('''
                REPLACE INTO positions
                (symbol, buy_price, buy_spent, amount, opened_at, regime_at_entry)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', (
                symbol, buy_price, buy_spent, amount,
                datetime.now().isoformat(), regime_at_entry
            ))
            conn.commit()
            conn.close()

    def remove_position(self, symbol: str) -> None:
        """Entfernt eine Position."""
        with self.lock:
            conn = self._connect()
            c = conn.cursor()
            c.execute('DELETE FROM positions WHERE symbol = ?', (symbol,))
            conn.commit()
            conn.close()

    def get_positions(self) -> List[Dict]:
        """Holt alle offenen Positionen."""
        with self.lock:
            conn = self._connect()
            c = conn.cursor()
            c.execute('''
                SELECT symbol, buy_price, buy_spent, amount, opened_at, regime_at_entry
                FROM positions
            ''')
            rows = c.fetchall()
            conn.close()

        return [
            {
                'symbol': r[0],
                'buy_price': r[1],
                'buy_spent': r[2],
                'amount': r[3],
                'opened_at': r[4],
                'regime_at_entry': r[5],
            }
            for r in rows
        ]

    def get_trades(self, symbol: str = None, side: str = None, limit: int = 500) -> List:
        """Holt Trades mit optionalen Filtern."""
        with self.lock:
            conn = self._connect()
            c = conn.cursor()

            query = 'SELECT * FROM trades WHERE 1=1'
            params = []

            if symbol:
                query += ' AND symbol = ?'
                params.append(symbol)
            if side:
                query += ' AND side = ?'
                params.append(side)

            query += ' ORDER BY timestamp DESC LIMIT ?'
            params.append(limit)

            c.execute(query, params)
            rows = c.fetchall()
            conn.close()
            return rows

    def get_trade_summary(self) -> Dict:
        """Zusammenfassung aller Trades."""
        with self.lock:
            conn = self._connect()
            c = conn.cursor()

            c.execute('''
                SELECT COUNT(*),
                       SUM(CASE WHEN profit_usdt > 0 THEN 1 ELSE 0 END),
                       SUM(CASE WHEN profit_usdt < 0 THEN 1 ELSE 0 END),
                       SUM(profit_usdt)
                FROM trades
                WHERE side = 'SELL'
            ''')
            row = c.fetchone()
            conn.close()

        total = row[0] or 0
        wins = row[1] or 0
        losses = row[2] or 0
        total_pnl = row[3] or 0.0

        return {
            'total_trades': total,
            'winning_trades': wins,
            'losing_trades': losses,
            'win_rate': (wins / total * 100) if total > 0 else 0.0,
            'total_pnl': total_pnl,
        }

    # ---------- shadow-signal API (V5.0) ----------

    def log_shadow_signal(
        self,
        symbol: str,
        strategy: str,
        direction: str,
        strength: float,
        entry: float,
        sl: float,
        tp: float,
        rejection_reason: str,
        features_json: Optional[str] = None,
        metadata_json: Optional[str] = None,
        regime: Optional[str] = None,
    ) -> Optional[int]:
        """Persist a rejected signal for later hypothetical-outcome resolution.

        Returns the row id, or None on failure (caller must keep working — shadow
        logging is best-effort, never fatal).
        """
        try:
            with self.lock:
                conn = self._connect()
                c = conn.cursor()
                c.execute(
                    '''INSERT INTO shadow_signals
                       (timestamp, symbol, strategy, direction, strength,
                        entry_price, stop_loss, take_profit, rejection_reason,
                        features_json, metadata_json, regime)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                    (datetime.now().isoformat(), symbol, strategy, direction,
                     float(strength), float(entry), float(sl), float(tp),
                     rejection_reason, features_json, metadata_json, regime),
                )
                rowid = c.lastrowid
                conn.commit()
                conn.close()
                return rowid
        except Exception:
            return None

    def get_unresolved_shadow_signals(self, limit: int = 200, max_age_hours: int = 24) -> List[Dict]:
        """Return shadow rows whose outcome is still NULL, oldest-first.

        max_age_hours bounds the lookback so the resolver doesn't try to fill
        rows whose OHLCV history has already aged out of the cache.
        """
        with self.lock:
            conn = self._connect()
            c = conn.cursor()
            c.execute(
                '''SELECT id, timestamp, symbol, strategy, direction, strength,
                          entry_price, stop_loss, take_profit, rejection_reason,
                          features_json, metadata_json, regime
                   FROM shadow_signals
                   WHERE outcome IS NULL
                     AND datetime(timestamp) >= datetime('now', ?)
                   ORDER BY timestamp ASC
                   LIMIT ?''',
                (f'-{int(max_age_hours)} hours', limit),
            )
            rows = c.fetchall()
            conn.close()
        cols = ['id', 'timestamp', 'symbol', 'strategy', 'direction', 'strength',
                'entry_price', 'stop_loss', 'take_profit', 'rejection_reason',
                'features_json', 'metadata_json', 'regime']
        return [dict(zip(cols, r)) for r in rows]

    def update_shadow_outcome(self, row_id: int, hypothetical_pnl_pct: float, outcome: str) -> None:
        try:
            with self.lock:
                conn = self._connect()
                conn.execute(
                    "UPDATE shadow_signals SET hypothetical_pnl_pct=?, outcome=?, resolved_at=? WHERE id=?",
                    (float(hypothetical_pnl_pct), outcome, datetime.now().isoformat(), int(row_id)),
                )
                conn.commit()
                conn.close()
        except Exception:
            pass

    def shadow_stats(self, hours: int = 24) -> List[Dict]:
        """Aggregate by rejection_reason: count, hypothetical win-rate, mean PnL.

        Used by /shadow_stats Telegram command. Highlights over-filtering: if any
        rejection_reason has >55% hypothetical win-rate the corresponding gate is
        likely too tight.
        """
        with self.lock:
            conn = self._connect()
            c = conn.cursor()
            c.execute(
                '''SELECT rejection_reason,
                          COUNT(*) AS n_total,
                          SUM(CASE WHEN outcome IS NOT NULL THEN 1 ELSE 0 END) AS n_resolved,
                          SUM(CASE WHEN outcome='win' THEN 1 ELSE 0 END) AS n_wins,
                          AVG(hypothetical_pnl_pct) AS avg_pnl
                   FROM shadow_signals
                   WHERE datetime(timestamp) >= datetime('now', ?)
                   GROUP BY rejection_reason
                   ORDER BY n_total DESC''',
                (f'-{int(hours)} hours',),
            )
            rows = c.fetchall()
            conn.close()
        out = []
        for r in rows:
            reason, total, resolved, wins, avg_pnl = r
            win_rate = (wins / resolved * 100.0) if resolved else 0.0
            out.append({
                'reason': reason,
                'total': total,
                'resolved': resolved or 0,
                'wins': wins or 0,
                'win_rate_pct': round(win_rate, 1),
                'avg_pnl_pct': round((avg_pnl or 0.0) * 100, 3),
            })
        return out

    def log_panic_event(self, reason: str, positions_closed: int, realised_pnl: float,
                        auto_resume_at: Optional[str] = None) -> None:
        try:
            with self.lock:
                conn = self._connect()
                conn.execute(
                    '''INSERT INTO panic_events
                       (timestamp, reason, positions_closed, realised_pnl, auto_resume_at)
                       VALUES (?, ?, ?, ?, ?)''',
                    (datetime.now().isoformat(), reason, int(positions_closed),
                     float(realised_pnl), auto_resume_at),
                )
                conn.commit()
                conn.close()
        except Exception:
            pass

    def vacuum(self) -> None:
        """Datenbank optimieren."""
        with self.lock:
            conn = self._connect()
            conn.execute("VACUUM")
            conn.close()

    def reset(self) -> None:
        """Loescht alle Trades und Positionen."""
        with self.lock:
            conn = self._connect()
            c = conn.cursor()
            c.execute("DELETE FROM trades")
            c.execute("DELETE FROM positions")
            conn.commit()
            conn.close()
