import time, logging, ccxt, pandas as pd
from typing import Optional, Dict
from config import EXCHANGE, API_KEY, API_SECRET, USE_SANDBOX, SYMBOLS

logger = logging.getLogger("V4Broker")

class Broker:
    def __init__(self, force_paper: bool = False):
        self.force_paper = force_paper
        self.exchange = None
        self.data_exchange = None
        has_keys = bool(API_KEY and API_SECRET)
        self.paper_mode = force_paper or not has_keys
        if self.paper_mode: self._init_paper()
        else:
            if not self._init_testnet():
                self.paper_mode = True
                self._init_paper()

    def _init_testnet(self) -> bool:
        try:
            self.exchange = getattr(ccxt, EXCHANGE)({'apiKey': API_KEY, 'secret': API_SECRET, 'enableRateLimit': True, 'options': {'defaultType': 'spot', 'recvWindow': 10000}})
            if USE_SANDBOX: self.exchange.set_sandbox_mode(True)
            self.exchange.fetch_balance()
            self.data_exchange = ccxt.binance({'enableRateLimit': True})
            logger.info("[Broker] TESTNET MODE")
            return True
        except Exception as e:
            logger.error(f"[Broker] Testnet-Init-Fehler: {e}")
            return False

    def _init_paper(self):
        self.data_exchange = ccxt.binance({'enableRateLimit': True})
        self.sim_balance = {'USDT': 10000.0}
        for s in SYMBOLS: self.sim_balance[s.split('/')[0]] = 0.0
        self.sim_positions = {}
        logger.info("[Broker] PAPER MODE")

    def _with_retry(self, func, retries=3, delay=1.0):
        for i in range(retries):
            try: return func()
            except Exception as e:
                if i == retries - 1: raise
                time.sleep(delay * (i + 1))

    def fetch_ohlcv(self, symbol, timeframe, limit=200):
        try:
            data = self._with_retry(lambda: self.data_exchange.fetch_ohlcv(symbol, timeframe, limit=limit))
            df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
            df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
            df.set_index('timestamp', inplace=True)
            return df
        except Exception as e:
            logger.error(f"[Broker] OHLCV {symbol}: {e}")
            return None

    def fetch_ticker(self, symbol):
        try: return self._with_retry(lambda: self.data_exchange.fetch_ticker(symbol))
        except: return None

    def fetch_balance(self):
        if self.paper_mode: return {'total': self.sim_balance.copy(), 'free': self.sim_balance.copy()}
        try: return self._with_retry(lambda: self.exchange.fetch_balance())
        except: return {'total': {'USDT': 10000.0}, 'free': {'USDT': 10000.0}}

    def create_market_buy_order(self, symbol, usdt_amount):
        if self.paper_mode: return self._tag_fill(self._paper_buy(symbol, usdt_amount), 'paper')
        try:
            o = self._with_retry(lambda: self.exchange.create_market_buy_order(symbol, None, {'quoteOrderQty': usdt_amount}))
            return self._tag_fill(o, 'taker')
        except Exception as e:
            logger.error(f"[Broker] Buy {symbol}: {e}")
            return None

    def _compute_postonly_price(self, symbol, ref_price, offset_bps: float = 1.0):
        """Snap a post-only buy to (best_bid + offset_bps/10000) so the order rests
        passively just above the bid. Falls back to ref_price * (1 - offset_bps/10000)
        if the order book can't be fetched."""
        try:
            ob = self._with_retry(lambda: self.exchange.fetch_order_book(symbol, limit=5))
            best_bid = float(ob['bids'][0][0]) if ob and ob.get('bids') else None
            if best_bid:
                return best_bid * (1 + offset_bps / 10000.0)
        except Exception:
            pass
        return ref_price * (1 - offset_bps / 10000.0)

    def create_limit_buy_with_fallback(self, symbol, usdt_amount, limit_price, timeout_sec=10):
        """Post-only limit buy with a 10s timeout, then market fallback.

        CCXT param compatibility: Binance accepts `postOnly: True` in recent CCXT
        versions, but older builds + some testnet endpoints require the lower-level
        `timeInForce: 'GTX'` syntax. We try the modern form first and fall back to
        GTX if the exchange rejects the kwarg, then to a market order if both fail.

        Tags the returned order dict with `fill_type ∈ {'maker','taker','paper'}` so
        downstream fee accounting (see fees.effective_fee) is exact — a maker rebate
        is only earned if the limit order actually rested and filled passively.
        """
        if self.paper_mode:
            return self._tag_fill(self._paper_buy(symbol, usdt_amount), 'paper')

        try:
            snapped_price = self._compute_postonly_price(symbol, limit_price)
            amount = usdt_amount / snapped_price
        except Exception as e:
            logger.warning(f"[Broker] post-only price snap failed for {symbol}: {e}")
            return self.create_market_buy_order(symbol, usdt_amount)

        order = self._place_postonly_buy(symbol, amount, snapped_price)
        if order is None:
            # Both postOnly and GTX flavours were rejected — go market.
            logger.info(f"[Broker] post-only rejected for {symbol}, falling back to market")
            return self.create_market_buy_order(symbol, usdt_amount)

        # Poll until filled, canceled, or timeout
        start = time.time()
        while time.time() - start < timeout_sec:
            time.sleep(1)
            try:
                o = self.exchange.fetch_order(order['id'], symbol)
            except Exception:
                continue
            if o.get('status') == 'closed':
                return self._tag_fill(o, 'maker')
            if o.get('status') == 'canceled':
                break
        try: self.exchange.cancel_order(order['id'], symbol)
        except Exception: pass
        return self.create_market_buy_order(symbol, usdt_amount)

    def _place_postonly_buy(self, symbol, amount, price):
        """Try modern `postOnly` kwarg first, then `timeInForce='GTX'`. Returns
        the order dict on success or None if both forms were rejected (caller
        falls back to a market order).
        """
        for params in ({'postOnly': True}, {'timeInForce': 'GTX'}):
            try:
                return self.exchange.create_limit_buy_order(symbol, amount, price, params)
            except Exception as e:
                logger.debug(f"[Broker] limit buy with {params} failed: {e}")
                continue
        return None

    def create_market_sell_order(self, symbol, amount):
        if self.paper_mode: return self._tag_fill(self._paper_sell(symbol, amount), 'paper')
        try:
            o = self._with_retry(lambda: self.exchange.create_market_sell_order(symbol, amount))
            return self._tag_fill(o, 'taker')
        except Exception as e:
            logger.error(f"[Broker] Sell {symbol}: {e}")
            return None

    @staticmethod
    def _tag_fill(order, fill_type: str):
        if order is None: return None
        try:
            order['fill_type'] = fill_type
        except Exception:
            pass
        return order

    def _paper_buy(self, symbol, usdt_amount):
        ticker = self.fetch_ticker(symbol)
        if not ticker: return None
        price = ticker['last']
        base = symbol.split('/')[0]
        amount = usdt_amount / price
        if self.sim_balance['USDT'] < usdt_amount: return None
        self.sim_balance['USDT'] -= usdt_amount
        self.sim_balance[base] = self.sim_balance.get(base, 0) + amount
        self.sim_positions[symbol] = {'side': 'long', 'amount': amount, 'entry_price': price}
        return {'id': 'paper', 'price': price, 'cost': usdt_amount, 'amount': amount, 'symbol': symbol, 'side': 'buy', 'average': price, 'fills': [{'price': price, 'qty': amount}]}

    def _paper_sell(self, symbol, amount):
        ticker = self.fetch_ticker(symbol)
        if not ticker or symbol not in self.sim_positions: return None
        price = ticker['last']
        base = symbol.split('/')[0]
        revenue = amount * price
        self.sim_balance[base] -= amount
        self.sim_balance['USDT'] += revenue
        del self.sim_positions[symbol]
        return {'id': 'paper', 'price': price, 'cost': revenue, 'amount': amount, 'symbol': symbol, 'side': 'sell', 'average': price, 'fills': [{'price': price, 'qty': amount}]}

    def fetch_all_tickers(self):
        try:
            all_t = self.data_exchange.fetch_tickers()
            return {s: all_t[s] for s in SYMBOLS if s in all_t}
        except: return {}

    def enough_liquidity(self, symbol, required_usdt):
        if self.paper_mode: return True
        try:
            ob = self._with_retry(lambda: self.exchange.fetch_order_book(symbol, limit=10))
            vol = sum(a[0]*a[1] for a in ob['asks'])
            return vol >= required_usdt
        except: return True

    @property
    def mode_label(self): return "PAPER" if self.paper_mode else "TESTNET"