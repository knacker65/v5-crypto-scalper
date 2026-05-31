import threading, sqlite3, logging, numpy as np, pandas as pd
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Iterable
from config import *
from config import RISK_KELLY_PRIOR_FRACTION, RISK_KELLY_PRIOR_WEIGHT
from fees import net_pnl_usdt, TAKER_FEE_RATE

logger = logging.getLogger("V4Risk")

@dataclass
class TradeRecord:
    symbol: str; entry_price: float; exit_price: float; pnl_pct: float; pnl_usdt: float
    is_win: bool; timestamp: datetime; position_size_usdt: float
    strategy_names: List[str] = field(default_factory=list)
    fees_usdt: float = 0.0; exit_reason: str = ""

@dataclass
class AccountState:
    total_balance: float = 10000.0; peak_balance: float = 10000.0; current_drawdown_pct: float = 0.0
    total_trades: int = 0; winning_trades: int = 0; losing_trades: int = 0
    gross_profit: float = 0.0; gross_loss: float = 0.0; committed_capital: float = 0.0
    starting_balance: float = 10000.0; daily_pnl: float = 0.0; daily_trades: int = 0
    last_trade_date: Optional[str] = None; session_start_time: Optional[datetime] = None
    @property
    def available_balance(self): return max(0.0, self.total_balance - self.committed_capital)

class RiskManager:
    def __init__(self, db_path=DB_FILE, base_position_pct=SCALPING_BASE_POSITION_PCT/100.0, max_position_pct=SCALPING_MAX_POSITION_PCT/100.0,
                 min_position_usdt=RISK_MIN_POSITION_USD, max_position_usdt=RISK_MAX_POSITION_USD,
                 kelly_fraction=RISK_KELLY_FRACTION, dd_warning_pct=RISK_DD_WARNING, dd_severe_pct=RISK_DD_SEVERE,
                 dd_pause_pct=RISK_DD_PAUSE, consec_slowdown=RISK_CONSEC_SLOWDOWN, consec_pause=RISK_CONSEC_PAUSE,
                 cooldown_min=RISK_COOLDOWN_MIN, min_trades_kelly=RISK_MIN_TRADES_KELLY, fee_rate=TAKER_FEE_RATE, max_pos=MAX_CONCURRENT_POSITIONS):
        self.db_path = db_path; self.base_position_pct = base_position_pct; self.max_position_pct = max_position_pct
        self.min_usdt = min_position_usdt; self.max_usdt = max_position_usdt; self.kelly_frac = kelly_fraction
        self.dd_warn = dd_warning_pct; self.dd_sev = dd_severe_pct; self.dd_pause = dd_pause_pct
        self.consec_slow = consec_slowdown; self.consec_pause = consec_pause; self.cool_min = cooldown_min
        self.min_trades = min_trades_kelly; self.fee_rate = fee_rate; self.max_pos = max_pos
        self.account = AccountState(); self.daily_loss_usdt = 0.0; self.last_reset_date = None
        self.trade_history: List[TradeRecord] = []; self.consecutive_losses = 0; self.last_loss_time = None
        self.kelly_stats = {'win_rate': 0.55, 'avg_win': 0.006, 'avg_loss': 0.0025, 'sample_size': 0}
        self.per_strategy_stats = {}; self.per_strategy_consec = {}
        self._committed: Dict[str, float] = {}; self._lock = threading.RLock()
        self._init_db(); self._load_history()

    def _init_db(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute('''CREATE TABLE IF NOT EXISTS trade_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, symbol TEXT, entry_price REAL, exit_price REAL,
            pnl_pct REAL, pnl_usdt REAL, fees_usdt REAL, is_win INTEGER, timestamp TEXT,
            position_size_usdt REAL, strategy_names TEXT, exit_reason TEXT)''')
        conn.commit(); conn.close()

    def _load_history(self):
        try:
            conn = sqlite3.connect(self.db_path, timeout=30)
            try: conn.execute("PRAGMA busy_timeout=30000")
            except Exception: pass
            df = pd.read_sql_query('SELECT * FROM trade_history ORDER BY timestamp DESC LIMIT 500', conn)
            conn.close()
            if len(df) >= self.min_trades:
                w, l = df[df['is_win']==1], df[df['is_win']==0]
                self.kelly_stats = {'win_rate': len(w)/len(df), 'avg_win': w['pnl_pct'].mean() if len(w)>0 else 0.006,
                                    'avg_loss': abs(l['pnl_pct'].mean()) if len(l)>0 else 0.0025, 'sample_size': len(df)}
        except: pass

    def sync_with_broker(self, broker, set_starting=False):
        try:
            bal = float(broker.fetch_balance().get('total', {}).get('USDT', 0.0))
            if bal <= 0: return False
            with self._lock:
                self.account.total_balance = bal
                if set_starting or self.account.starting_balance == 10000.0: self.account.starting_balance = bal
                if bal > self.account.peak_balance: self.account.peak_balance = bal
                self.account.current_drawdown_pct = (self.account.peak_balance - bal) / self.account.peak_balance if self.account.peak_balance > 0 else 0
            return True
        except: return False

    def sync_open_positions(self, positions):
        with self._lock:
            self._committed = {s: p.get('buy_spent', 0) for s, p in positions.items()}
            self.account.committed_capital = sum(self._committed.values())

    def commit_capital(self, symbol, amount):
        with self._lock:
            self._committed[symbol] = self._committed.get(symbol, 0) + amount
            self.account.committed_capital = sum(self._committed.values())

    def release_capital(self, symbol, release_usdt):
        with self._lock:
            cur = self._committed.get(symbol, 0)
            new_val = max(0.0, cur - release_usdt)
            if new_val <= 1e-6: self._committed.pop(symbol, None)
            else: self._committed[symbol] = new_val
            self.account.committed_capital = sum(self._committed.values())

    def calculate_kelly_fraction(self, strategy=None):
        """Two-stage Bayesian shrinkage:

        Stage 1 (existing): shrink the win-rate p toward 0.5 with prior weight
            RISK_KELLY_SHRINKAGE. Reduces variance when sample is small.

        Stage 2 (V5.0): shrink the resulting Kelly *fraction* toward a conservative
            prior f_prior using `n` observed trades vs prior weight `k`:
                f_shrunk = (n * f_kelly + k * f_prior) / (n + k)

        Proof:
            n -> infinity  ⇒  f_shrunk -> f_kelly   (let the data speak)
            n -> 0         ⇒  f_shrunk -> f_prior   (don't bet the farm cold)
            n = k          ⇒  f_shrunk = (f_kelly + f_prior) / 2  (equal weight)

        The final fraction is multiplied by self.kelly_frac (Half-Kelly = 0.5) and
        clipped to [0, 0.02] (2% of equity per trade hard cap).
        """
        stats = self.per_strategy_stats.get(strategy) if strategy and strategy in self.per_strategy_stats else self.kelly_stats
        if stats.get('sample_size', 0) < self.min_trades:
            return self.base_position_pct
        p, avg_w, avg_l = stats['win_rate'], stats['avg_win'], stats['avg_loss']
        n = stats['sample_size']

        # Stage 1: win-rate shrinkage toward 0.5
        p_shrink = (p * n + 0.5 * RISK_KELLY_SHRINKAGE) / (n + RISK_KELLY_SHRINKAGE)
        b = avg_w / avg_l if avg_l > 0 else 0.0
        if b <= 0 or p_shrink <= 0.5:
            f_kelly = 0.0
        else:
            f_kelly = (b * p_shrink - (1 - p_shrink)) / b
            f_kelly = max(0.0, f_kelly)

        # Stage 2: Kelly-fraction shrinkage toward conservative prior f_prior=0.005
        f_prior = RISK_KELLY_PRIOR_FRACTION
        k = RISK_KELLY_PRIOR_WEIGHT
        f_shrunk = (n * f_kelly + k * f_prior) / (n + k)

        return max(0.0, min(0.02, f_shrunk * self.kelly_frac))

    def calculate_position_size(self, symbol, price, atr, vol_pct=50.0, regime_adj=1.0, strategies=None):
        with self._lock:
            avail = self.account.available_balance
            kelly_fracs = [self.calculate_kelly_fraction(s) for s in (strategies or [None])]
            base_frac = max(kelly_fracs)
            
            # Volatility Targeting (Inverse Vol)
            vol_factor = max(0.3, min(1.3, 1.0 - (vol_pct - 50) / 100.0))
            if atr > 0: vol_factor *= (0.005 / max(0.002, atr / price))
            
            dd = self.account.current_drawdown_pct
            dd_factor = 0.0 if dd >= self.dd_pause else (0.2 if dd >= self.dd_sev else (0.4 if dd >= self.dd_warn else 1.0))
            loss_factor = 0.0 if self.consecutive_losses >= self.consec_pause else max(0.2, 0.85**self.consecutive_losses) if self.consecutive_losses >= self.consec_slow else 1.0
            
            today = datetime.now().strftime('%Y-%m-%d')
            if self.last_reset_date != today: self.last_reset_date = today; self.daily_loss_usdt = 0.0
            daily_factor = 0.0 if self.daily_loss_usdt >= self.account.starting_balance * MAX_DAILY_LOSS_PCT else 1.0
            
            pos_factor = 0.0 if len(self._committed) >= self.max_pos else 1.0
            combined = base_frac * vol_factor * dd_factor * loss_factor * regime_adj * daily_factor * pos_factor
            size = max(self.min_usdt, min(self.max_usdt, avail * combined))
            return round(size, 2), {'combined': combined, 'dd': dd, 'consec': self.consecutive_losses}

    def record_trade(self, rec: TradeRecord):
        with self._lock:
            self.trade_history.append(rec); self.account.total_trades += 1; self.account.daily_trades += 1
            if rec.is_win:
                self.account.winning_trades += 1; self.account.gross_profit += rec.pnl_usdt
                self.consecutive_losses = 0
            else:
                self.account.losing_trades += 1; self.account.gross_loss += abs(rec.pnl_usdt)
                self.daily_loss_usdt += abs(rec.pnl_usdt); self.consecutive_losses += 1; self.last_loss_time = datetime.now()
            self.account.total_balance += rec.pnl_usdt; self.account.daily_pnl += rec.pnl_usdt
            if self.account.total_balance > self.account.peak_balance: self.account.peak_balance = self.account.total_balance
            self.account.current_drawdown_pct = (self.account.peak_balance - self.account.total_balance) / self.account.peak_balance if self.account.peak_balance > 0 else 0
            for s in rec.strategy_names:
                st = self.per_strategy_stats.setdefault(s, {'win_rate':0, 'avg_win':0.006, 'avg_loss':0.0025, 'sample_size':0, 'wins':0, 'losses':0, 'sum_w':0, 'sum_l':0})
                st['sample_size'] += 1
                if rec.is_win: st['wins']+=1; st['sum_w']+=rec.pnl_pct
                else: st['losses']+=1; st['sum_l']+=abs(rec.pnl_pct)
                st['win_rate'] = st['wins']/st['sample_size']
                st['avg_win'] = st['sum_w']/max(1,st['wins']); st['avg_loss'] = st['sum_l']/max(1,st['losses'])
                self.per_strategy_consec[s] = 0 if rec.is_win else self.per_strategy_consec.get(s, 0) + 1
        self._persist(rec)

    def _persist(self, rec):
        try:
            conn = sqlite3.connect(self.db_path, timeout=30)
            try: conn.execute("PRAGMA busy_timeout=30000")
            except Exception: pass
            conn.execute("INSERT INTO trade_history (symbol, entry_price, exit_price, pnl_pct, pnl_usdt, fees_usdt, is_win, timestamp, position_size_usdt, strategy_names, exit_reason) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (rec.symbol, rec.entry_price, rec.exit_price, rec.pnl_pct, rec.pnl_usdt, rec.fees_usdt, 1 if rec.is_win else 0, rec.timestamp.isoformat(), rec.position_size_usdt, ",".join(rec.strategy_names), rec.exit_reason))
            conn.commit(); conn.close()
        except: pass

    def get_status_report(self):
        with self._lock:
            t = max(1, self.account.total_trades)
            return {'balance': round(self.account.total_balance, 2), 'available': round(self.account.available_balance, 2),
                    'committed': round(self.account.committed_capital, 2), 'peak': round(self.account.peak_balance, 2),
                    'drawdown_pct': round(self.account.current_drawdown_pct*100, 2), 'total_trades': self.account.total_trades,
                    'win_rate': round(self.account.winning_trades/t*100, 1), 'profit_factor': round(self.account.gross_profit/max(1e-10, self.account.gross_loss), 2),
                    'consecutive_losses': self.consecutive_losses, 'kelly_fraction': round(self.calculate_kelly_fraction()*100, 2),
                    'is_paused': self.account.current_drawdown_pct >= self.dd_pause, 'daily_pnl': round(self.account.daily_pnl, 2),
                    'open_positions': len(self._committed)}

    def check_cooldown(self):
        with self._lock:
            if self.consecutive_losses >= self.consec_pause and self.last_loss_time:
                rem = timedelta(minutes=self.cool_min) - (datetime.now() - self.last_loss_time)
                if rem.total_seconds() > 0: return False, f"Cooldown {int(rem.total_seconds()//60)}m"
            return True, "ok"

    def reset_after_cooldown(self):
        with self._lock:
            if self.last_loss_time and (datetime.now() - self.last_loss_time) >= timedelta(minutes=self.cool_min):
                self.consecutive_losses = 0; return True, "Reset"
            return False, "No"