import os
from dotenv import load_dotenv
load_dotenv()

EXCHANGE = 'binance'
SYMBOLS = ['BTC/USDT', 'ETH/USDT', 'SOL/USDT', 'BNB/USDT', 'XRP/USDT', 
           'ADA/USDT', 'DOGE/USDT', 'MATIC/USDT', 'DOT/USDT', 'LINK/USDT', 'AVAX/USDT']
USE_SANDBOX = True
FORCE_PAPER = False
API_KEY = os.getenv('BINANCE_TEST_API_KEY', '')
API_SECRET = os.getenv('BINANCE_TEST_SECRET', '')

SCALPING_TIMEFRAME = '5m'
SCALPING_CHECK_INTERVAL = 5
SCALPING_COOLDOWN_SECONDS = 60
SCALPING_SESSION_FILTER = True
SCALPING_ACTIVE_HOURS = list(range(7, 24))

VOTING_MODE = "consensus"
VOTING_MIN_VOTES = 2
VOTING_MIN_WEIGHT = 1.5
VOTING_USE_RR_FILTER = True
VOTING_MIN_RR = 1.8
MIN_SIGNAL_STRENGTH = 0.55
CORRELATION_BLOCK_THRESHOLD = 0.75  # Block concurrent entries when |corr| > 0.75 (V5.0 spec)

STRATEGIES = {
    'MeanReversion': {'enabled': True, 'weight': 1.0, 'target_fraction': 0.25, 'desired_size_usdt': 100.0, 'params': {'rsi_period': 14, 'bb_period': 20, 'bb_std': 1.8}},
    'Momentum': {'enabled': True, 'weight': 1.2, 'target_fraction': 0.25, 'desired_size_usdt': 100.0, 'params': {'rsi_period': 14, 'rsi_min': 55.0, 'rsi_max': 72.0, 'ema_fast': 9, 'ema_slow': 21, 'volume_multiplier': 1.3, 'tp_atr_mult': 3.0, 'sl_atr_mult': 1.5}},
    'Breakout': {'enabled': True, 'weight': 1.0, 'target_fraction': 0.25, 'desired_size_usdt': 100.0, 'params': {'bb_period': 20, 'bb_std': 2.0, 'kc_period': 20, 'kc_mult': 1.5, 'squeeze_lookback': 50, 'volume_multiplier': 2.0, 'tp_atr_mult': 2.5, 'sl_atr_mult': 1.5, 'adx_min': 25.0}},
    'SupportResistance': {'enabled': True, 'weight': 1.1, 'target_fraction': 0.25, 'desired_size_usdt': 100.0, 'params': {'fractal_lookback': 5, 'touch_tolerance': 0.004, 'rsi_period': 14, 'rsi_min': 28.0, 'rsi_max': 45.0, 'sl_buffer_pct': 0.005}},
}

SCALPING_RSI_PERIOD = 14
SCALPING_RSI_OVERSOLD = 32
SCALPING_RSI_OVERSOLD_HIGH_VOL = 38
SCALPING_RSI_OVERSOLD_LOW_VOL = 28
SCALPING_BB_PERIOD = 20
SCALPING_BB_STD = 1.8
SCALPING_PROFIT_TARGET = 0.008
SCALPING_PROFIT_TARGET_HIGH_VOL = 0.015
SCALPING_PROFIT_TARGET_LOW_VOL = 0.005
SCALPING_HARD_STOP_PCT = 0.0025
SCALPING_HARD_STOP_PCT_HIGH_VOL = 0.0035
SCALPING_HARD_STOP_PCT_LOW_VOL = 0.0015
SCALPING_TP1_PCT = 0.003
SCALPING_TP1_SIZE_FRACTION = 0.5
SCALPING_BREAKEVEN_AFTER_TP1 = True
SCALPING_MAX_SPREAD_PCT = 0.0015
SCALPING_VOLATILITY_ATR_PERIOD = 14

MAX_CONCURRENT_POSITIONS = 3
TRAILING_STOP_ATR_MULT = 2.5
TRAILING_STOP_ACTIVATE_RR = 1.5

SIGNAL_LOG_FILE = 'v44_signal_strengths.csv'
STATUS_LOG_FILE = 'v44_status.csv'
LOG_ALL_SIGNAL_STRENGTHS = True

ENABLE_REGIME_DETECTOR = True
REGIME_ADX_PERIOD = 14
REGIME_ADX_TREND = 35.0
REGIME_ADX_STRONG = 50.0
REGIME_VOL_HIGH = 75.0
REGIME_VOL_LOW = 25.0
REGIME_EMA_FAST = 9
REGIME_EMA_MEDIUM = 21
REGIME_RSI_OVERRIDE_ENABLED = True
REGIME_RSI_OVERRIDE_THRESHOLD = 22
REGIME_TREND_EXHAUSTION_ENABLED = True
REGIME_DI_CONVERGENCE_THRESHOLD = 5.0

ENABLE_ROTATOR = True
ROTATOR_MIN_ALLOC = 0.10
ROTATOR_MAX_ALLOC = 0.40
ROTATOR_REBALANCE_MINUTES = 30
ROTATOR_VOL_WEIGHT = 0.40
ROTATOR_MR_WEIGHT = 0.35
ROTATOR_TREND_WEIGHT = 0.25

ENABLE_ENHANCED_RISK = True
RISK_KELLY_MODE = "KELLY_HALF"
RISK_KELLY_FRACTION = 0.5
RISK_KELLY_SHRINKAGE = 30   # Bayesian prior weight on the *win-rate* (legacy V4.4d term)
# V5.0 — Kelly-fraction shrinkage toward a conservative prior. Used in addition to the
# win-rate shrinkage above; the two operate on different parameters in the Kelly formula.
RISK_KELLY_PRIOR_FRACTION = 0.005   # f_prior — half a percent of capital, very conservative
RISK_KELLY_PRIOR_WEIGHT = 50         # k — equivalent sample size for the prior
RISK_MIN_POSITION_USD = 50.0
RISK_MAX_POSITION_USD = 150.0
SCALPING_BASE_POSITION_PCT = 1.0
SCALPING_MAX_POSITION_PCT = 5.0
RISK_DD_WARNING = 0.03
RISK_DD_SEVERE = 0.06
RISK_DD_PAUSE = 0.09
RISK_CONSEC_SLOWDOWN = 2
RISK_CONSEC_PAUSE = 4
RISK_COOLDOWN_MIN = 60
RISK_MIN_TRADES_KELLY = 30
MAX_DAILY_LOSS_PCT = 0.04

ENABLE_AI_META_LABELING = True
AI_RETRAIN_TRADES_THRESHOLD = 100
AI_MIN_PNL_PRED_THRESHOLD = 0.0015

ENABLE_TELEGRAM = True
TELEGRAM_TOKEN = os.getenv('TELEGRAM_TOKEN', '')
TELEGRAM_CHAT_ID = os.getenv('TELEGRAM_CHAT_ID', '')
STATUS_REPORT_INTERVAL_MIN = 60
TELEGRAM_HEARTBEAT_INTERVAL_MIN = 30
TELEGRAM_LIVE_STATUS_INTERVAL_MIN = 15
TELEGRAM_DAILY_SUMMARY_HOUR = 23

DB_FILE = 'scalping_v44d.db'
GUI_PORT = 8080
GUI_REFRESH_SECONDS = 10
LOG_FILE = 'v44d_bot.log'
LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUP_COUNT = 3