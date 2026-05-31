"""
signal_logger_v44.py - Signal-Staerke Logger
============================================
Loggt die Staerke von ALLEN Signalen - auch rejected ones.
Nach ~200 Trades: Plotte Histogramm der Staerken von Gewinn- vs Verlust-Trades.
Dann passe MIN_SIGNAL_STRENGTH an (filtere bottom 30-40%).

CSV-Format:
  timestamp,symbol,strategy,strength,was_accepted,direction,
  entry_price,sl,tp,rr,vol_percentile,rsi,exit_pnl,exit_reason
"""

import csv
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from config import SIGNAL_LOG_FILE, LOG_ALL_SIGNAL_STRENGTHS

logger = logging.getLogger("V4SignalLog")


class SignalStrengthLogger:
    """
    Loggt jede einzelne Signal-Entscheidung fuer spaetere Analyse.
    """

    HEADER = (
        "timestamp,symbol,strategy,strength,was_accepted,direction,"
        "entry_price,stop_loss,take_profit,r_r_ratio,vol_percentile,"
        "rsi,volume_ratio,spread_pct,metadata_json,exit_pnl,exit_reason\n"
    )

    def __init__(self, filepath: str = SIGNAL_LOG_FILE):
        self.filepath = filepath
        self._lock = threading.Lock()
        self._ensure_file()
        self.stats = {
            'total_logged': 0,
            'accepted': 0,
            'rejected': 0,
            'by_strategy': {},
        }

    def _ensure_file(self) -> None:
        path = Path(self.filepath)
        if not path.exists() or path.stat().st_size == 0:
            with open(self.filepath, 'w', encoding='utf-8') as f:
                f.write(self.HEADER)

    def log_signal(
        self,
        symbol: str,
        strategy_name: str,
        strength: float,
        was_accepted: bool,
        direction: str = "LONG",
        entry_price: float = 0.0,
        stop_loss: float = 0.0,
        take_profit: float = 0.0,
        vol_percentile: float = 50.0,
        rsi: Optional[float] = None,
        volume_ratio: Optional[float] = None,
        spread_pct: Optional[float] = None,
        metadata: Optional[Dict] = None,
        reject_reason: str = "",
    ) -> None:
        """Loggt ein Signal - egal ob accepted oder rejected."""
        if not LOG_ALL_SIGNAL_STRENGTHS:
            return

        # R:R berechnen
        rr = 0.0
        if entry_price > stop_loss and stop_loss > 0:
            rr = (take_profit - entry_price) / (entry_price - stop_loss)

        # Metadata als JSON-String
        import json
        meta_str = json.dumps(metadata) if metadata else ""

        line = (
            f"{datetime.now().isoformat()},"
            f"{symbol},"
            f"{strategy_name},"
            f"{strength:.4f},"
            f"{'1' if was_accepted else '0'},"
            f"{direction},"
            f"{entry_price:.6f},"
            f"{stop_loss:.6f},"
            f"{take_profit:.6f},"
            f"{rr:.2f},"
            f"{vol_percentile:.1f},"
            f"{rsi if rsi is not None else ''},"
            f"{volume_ratio if volume_ratio is not None else ''},"
            f"{spread_pct if spread_pct is not None else ''},"
            f'"{meta_str}",'
            f","  # exit_pnl (wird spaeter gefuellt)
            f"{reject_reason}\n"
        )

        with self._lock:
            with open(self.filepath, 'a', encoding='utf-8') as f:
                f.write(line)

        # Stats aktualisieren
        self.stats['total_logged'] += 1
        if was_accepted:
            self.stats['accepted'] += 1
        else:
            self.stats['rejected'] += 1

        strat = self.stats['by_strategy'].setdefault(strategy_name, {
            'total': 0, 'accepted': 0, 'rejected': 0
        })
        strat['total'] += 1
        if was_accepted:
            strat['accepted'] += 1
        else:
            strat['rejected'] += 1

    def log_exit_for_signal(
        self,
        symbol: str,
        strategy_name: str,
        entry_price: float,
        exit_pnl: float,
        exit_reason: str,
    ) -> None:
        """Markiert ein vorher geloggtes Signal mit Exit-PnL."""
        # Vereinfacht: Wir loggen den Exit separat
        with self._lock:
            with open(self.filepath, 'a', encoding='utf-8') as f:
                f.write(
                    f"{datetime.now().isoformat()},"
                    f"{symbol},"
                    f"{strategy_name}_EXIT,"
                    f",,,"
                    f"{entry_price:.6f},,,,,,,,,"
                    f"{exit_pnl:.4f},"
                    f"{exit_reason}\n"
                )

    def get_stats(self) -> Dict:
        """Gibt aktuelle Logging-Statistiken zurueck."""
        return dict(self.stats)

    def analyze_strength_distribution(self) -> Optional[Dict]:
        """
        Analysiert die Signal-Staerke-Verteilung.
        Gibt Empfehlung fuer MIN_SIGNAL_STRENGTH.
        """
        try:
            import pandas as pd
            df = pd.read_csv(self.filepath)

            if len(df) < 50:
                return {
                    'status': 'not_enough_data',
                    'message': f'Nur {len(df)} Signale geloggt. Warte auf ~200.',
                    'current_min_strength': 0.50,
                }

            # Nur accepted Signals mit Exit-Daten
            accepted = df[df['was_accepted'] == 1].copy()

            if len(accepted) < 20:
                return {
                    'status': 'not_enough_exits',
                    'message': f'Nur {len(accepted)} accepted Signals. Warte auf mehr.',
                    'all_signals_count': len(df),
                    'accepted_count': len(accepted),
                }

            # Staerke-Verteilung
            strengths = df['strength'].dropna()
            accepted_strengths = accepted['strength'].dropna()

            # Percentile-Empfehlungen
            p30 = strengths.quantile(0.30)
            p40 = strengths.quantile(0.40)
            p50 = strengths.quantile(0.50)

            return {
                'status': 'ready',
                'total_signals': len(df),
                'accepted_signals': len(accepted),
                'rejected_signals': len(df[df['was_accepted'] == 0]),
                'strength_distribution': {
                    'min': round(strengths.min(), 3),
                    'max': round(strengths.max(), 3),
                    'mean': round(strengths.mean(), 3),
                    'median': round(strengths.median(), 3),
                    'std': round(strengths.std(), 3),
                },
                'threshold_recommendations': {
                    'filter_bottom_30%': round(p30, 3),
                    'filter_bottom_40%': round(p40, 3),
                    'filter_bottom_50%': round(p50, 3),
                },
                'by_strategy': {
                    name: {
                        'count': len(g),
                        'avg_strength': round(g['strength'].mean(), 3),
                        'acceptance_rate': round(
                            len(g[g['was_accepted'] == 1]) / len(g) * 100, 1
                        ),
                    }
                    for name, g in df.groupby('strategy')
                },
            }
        except Exception as e:
            return {'status': 'error', 'message': str(e)}

    def print_recommendation(self) -> None:
        """Druckt eine Empfehlung basierend auf den Daten."""
        result = self.analyze_strength_distribution()
        if result['status'] == 'ready':
            rec = result['threshold_recommendations']
            print("\n" + "=" * 60)
            print("  SIGNAL-STAeRKE ANALYSE")
            print("=" * 60)
            print(f"  Total Signals: {result['total_signals']}")
            print(f"  Accepted: {result['accepted_signals']}")
            print(f"  Rejected: {result['rejected_signals']}")
            print(f"\n  Staerke-Verteilung:")
            dist = result['strength_distribution']
            print(f"    Min: {dist['min']:.3f} | Max: {dist['max']:.3f}")
            print(f"    Mean: {dist['mean']:.3f} | Median: {dist['median']:.3f}")
            print(f"\n  Empfohlene MIN_SIGNAL_STRENGTH:")
            print(f"    Filter bottom 30%: {rec['filter_bottom_30%']:.3f}")
            print(f"    Filter bottom 40%: {rec['filter_bottom_40%']:.3f}")
            print(f"    Filter bottom 50%: {rec['filter_bottom_50%']:.3f}")
            print("\n  Tipp: Setze MIN_SIGNAL_STRENGTH auf den 30-40% Wert")
            print("=" * 60 + "\n")
        else:
            print(f"\n[SignalLog] {result.get('message', 'No data yet')}\n")
