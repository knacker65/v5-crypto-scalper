import sqlite3, threading, logging
from datetime import datetime
from typing import Dict, Optional, Any
from config import DB_FILE, GUI_PORT, GUI_REFRESH_SECONDS
import numpy as np

logger = logging.getLogger("V4Dashboard")
try:
    from flask import Flask, render_template_string, jsonify
    import plotly.graph_objs as go
    _FLASK = True
except Exception:
    _FLASK = False

HTML = """
<h1>V5.0 Dashboard</h1>
<p>Balance: ${{ "%.2f"|format(balance) }} | Peak: ${{ "%.2f"|format(peak) }} | DD: {{ "%.2f"|format(dd) }}%</p>
<p>Trades: {{ trades }} | WR: {{ "%.1f"|format(wr) }}% | PF: {{ "%.2f"|format(pf) }}</p>
<p>Sharpe: {{ "%.2f"|format(sharpe) }} | Sortino: {{ "%.2f"|format(sortino) }} | Calmar: {{ "%.2f"|format(calmar) }}</p>
{{ chart|safe }}
"""


class BotDashboard:
    """Flask + Plotly dashboard. Pulls performance ratios from MasterCoordinator
    when one is wired in, otherwise from the local trade_history table directly.
    """

    def __init__(self, risk_manager=None, coordinator=None, port: int = GUI_PORT):
        self.rm = risk_manager
        self.coord = coordinator
        self.port = port
        self.app = Flask("V4") if _FLASK else None
        self._thread = None
        self._running = False
        if self.app:
            @self.app.route("/")
            def idx():
                return render_template_string(HTML, **self._data())

            @self.app.route("/api/status")
            def api():
                return jsonify(self._data())

    def _data(self) -> Dict[str, Any]:
        d = {'balance': 10000.0, 'peak': 10000.0, 'dd': 0.0, 'trades': 0,
             'wr': 0.0, 'pf': 0.0, 'sharpe': 0.0, 'sortino': 0.0, 'calmar': 0.0, 'chart': ''}
        if self.rm:
            s = self.rm.get_status_report()
            d.update({
                'balance': s['balance'], 'peak': s['peak'], 'dd': s['drawdown_pct'],
                'trades': s['total_trades'], 'wr': s['win_rate'], 'pf': s['profit_factor'],
            })
        # Prefer coordinator's performance_ratios when available — it includes Sortino & Calmar.
        ratios = self._ratios()
        d.update({
            'sharpe': ratios.get('sharpe', 0.0),
            'sortino': ratios.get('sortino', 0.0),
            'calmar': ratios.get('calmar', 0.0),
        })
        d['chart'] = self._chart()
        return d

    def _ratios(self) -> Dict[str, float]:
        if self.coord is not None and hasattr(self.coord, 'performance_ratios'):
            try:
                return self.coord.performance_ratios()
            except Exception:
                pass
        # Local fallback: just compute Sharpe from trade_history.
        try:
            conn = sqlite3.connect(DB_FILE, timeout=30)
            try: conn.execute("PRAGMA busy_timeout=30000")
            except Exception: pass
            rows = conn.execute(
                "SELECT pnl_pct FROM trade_history WHERE is_win IS NOT NULL"
            ).fetchall()
            conn.close()
            if len(rows) < 10:
                return {}
            r = np.array([x[0] for x in rows if x[0] is not None], dtype=float)
            std = float(np.std(r, ddof=1)) if len(r) > 1 else 0.0
            mean = float(np.mean(r))
            sharpe = (mean / std * np.sqrt(252 * 48)) if std > 1e-10 else 0.0
            neg = r[r < 0]
            std_n = float(np.std(neg, ddof=1)) if len(neg) > 1 else 0.0
            sortino = (mean / std_n * np.sqrt(252 * 48)) if std_n > 1e-10 else 0.0
            return {'sharpe': sharpe, 'sortino': sortino, 'calmar': 0.0}
        except Exception:
            return {}

    def _chart(self) -> str:
        try:
            conn = sqlite3.connect(DB_FILE, timeout=30)
            try: conn.execute("PRAGMA busy_timeout=30000")
            except Exception: pass
            rows = conn.execute(
                "SELECT pnl_usdt FROM trade_history WHERE is_win IS NOT NULL ORDER BY timestamp"
            ).fetchall()
            conn.close()
            if not rows:
                return ""
            bal = [10000 + sum(r[0] for r in rows[:i + 1]) for i in range(len(rows))]
            fig = go.Figure(go.Scatter(y=bal, mode='lines', fill='tozeroy'))
            fig.update_layout(paper_bgcolor='#111', plot_bgcolor='#111', font_color='#fff', height=400)
            return fig.to_html(full_html=False, include_plotlyjs='cdn')
        except Exception:
            return ""

    def start(self):
        if not self.app or self._running:
            return
        self._running = True
        self._thread = threading.Thread(
            target=lambda: self.app.run('0.0.0.0', self.port, debug=False, use_reloader=False),
            daemon=True,
        )
        self._thread.start()
