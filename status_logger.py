"""
status_logger_v43.py - Kompakte Status-Logdatei
================================================
Schreibt jede Minute eine kompakte Status-Zeile:
  TIMESTAMP | BALANCE | PEAK | DD% | TRADES | WR% | PF | P&L/Trade | OPEN_POS

Einfach zu parsen fuer externe Tools oder Monitoring.
"""

import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import STATUS_LOG_FILE

logger = logging.getLogger("V4StatusLogger")


class StatusLogger:
    """Schreibt kompakte Status-Zeilen in eine Logdatei."""

    HEADER = "timestamp,balance,peak,dd_pct,trades,win_rate,profit_factor,pnl_per_trade,open_pos,consec_losses,daily_pnl,session_return_pct\n"

    def __init__(self, filepath: str = STATUS_LOG_FILE):
        self.filepath = filepath
        self._lock = threading.Lock()
        self._ensure_header()

    def _ensure_header(self) -> None:
        """Stellt sicher dass die Datei einen Header hat."""
        path = Path(self.filepath)
        if not path.exists() or path.stat().st_size == 0:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                f.write(self.HEADER)

    def log_status(self, risk_manager) -> None:
        """Loggt den aktuellen Status in die Datei."""
        try:
            status = risk_manager.get_status_report()

            trades = max(1, status.get('total_trades', 0))
            pnl_per_trade = status.get('session_return', 0.0) / trades if trades > 0 else 0.0

            line = (
                f"{datetime.now().isoformat()},"
                f"{status.get('balance', 0.0):.2f},"
                f"{status.get('peak', 0.0):.2f},"
                f"{status.get('drawdown_pct', 0.0):.2f},"
                f"{status.get('total_trades', 0)},"
                f"{status.get('win_rate', 0.0):.1f},"
                f"{status.get('profit_factor', 0.0):.2f},"
                f"{pnl_per_trade:.2f},"
                f"{status.get('open_positions', 0)},"
                f"{status.get('consecutive_losses', 0)},"
                f"{status.get('daily_pnl', 0.0):.2f},"
                f"{status.get('session_return_pct', 0.0):.2f}\n"
            )

            with self._lock:
                with open(self.filepath, 'a', encoding='utf-8') as f:
                    f.write(line)

        except Exception as e:
            logger.debug("[StatusLogger] Fehler: %s", e)

    def get_last_n_lines(self, n: int = 100) -> list:
        """Holt die letzten N Zeilen (fuer Dashboard/API)."""
        try:
            with self._lock:
                with open(self.filepath, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
            # Ueberspringe Header, nimm die letzten n
            data_lines = lines[1:] if len(lines) > 1 else []
            return data_lines[-n:] if len(data_lines) > n else data_lines
        except Exception:
            return []
