import queue, threading, time, logging, re, asyncio
from typing import Optional, Dict, Callable
from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID

logger = logging.getLogger("V4Telegram")

class TelegramNotifier:
    def __init__(self, token=None, chat_id=None):
        self.token = token or TELEGRAM_TOKEN
        self.chat_id = chat_id or TELEGRAM_CHAT_ID
        self._callbacks = {}
        self._out_queue = queue.Queue()
        self._thread = None
        self._running = False
        self.enabled = False
        if not self.token or not self.chat_id: return
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        time.sleep(2)
        self.enabled = True

    def _run(self):
        from telegram.ext import Application, CommandHandler
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        app = Application.builder().token(self.token).build()
        self._app = app
        
        cmds = {'status': self._status, 'balance': self._status, 'trades': self._trades,
                'positions': self._pos, 'panic': self._panic, 'resume': self._resume, 'ai': self._ai,
                'shadow_stats': self._shadow_stats, 'stats': self._stats}
        for c, h in cmds.items():
            app.add_handler(CommandHandler(c, h))
            
        async def sender():
            while self._running:
                try:
                    txt = self._out_queue.get_nowait()
                    await app.bot.send_message(chat_id=self.chat_id, text=txt, parse_mode="HTML")
                except queue.Empty: await asyncio.sleep(0.5)
                except: pass
                
        async def main():
            await app.initialize(); await app.start()
            await app.updater.start_polling(drop_pending_updates=True)
            asyncio.create_task(sender())
            while self._running: await asyncio.sleep(1)
            await app.stop()
            
        loop.run_until_complete(main())

    def register_callbacks(self, coordinator):
        self.coord = coordinator

    async def _status(self, update, context):
        s = self.coord.get_status()['risk']
        await update.message.reply_text(f"💰 Balance: ${s['balance']:,.2f}\n📉 DD: {s['drawdown_pct']:.2f}%\n📊 WR: {s['win_rate']:.1f}%", parse_mode="HTML")

    async def _trades(self, update, context):
        await update.message.reply_text("Check Dashboard for full trade list.")

    async def _pos(self, update, context):
        pos = self.coord.allocator.symbol_owners
        await update.message.reply_text(f"Open Positions: {len(pos)}\n{pos}", parse_mode="HTML")

    async def _panic(self, update, context):
        self.coord.activate_kill_switch("manual_panic")
        await update.message.reply_text("🚨 PANIC BUTTON PRESSED. All positions closing. Trading halted for 1 hour.", parse_mode="HTML")

    async def _resume(self, update, context):
        self.coord.deactivate_kill_switch()
        await update.message.reply_text("▶️ Trading Resumed.", parse_mode="HTML")

    async def _ai(self, update, context):
        # Prefer the AIMonitor view (decay/SLA/anomaly composite); fall back to raw status.
        monitor = getattr(self.coord, 'ai_monitor', None)
        if monitor is not None and hasattr(monitor, 'format_summary'):
            try:
                await update.message.reply_text(monitor.format_summary(), parse_mode="HTML")
                return
            except Exception:
                pass
        ai = self.coord.ai_layer
        s = ai.status() if hasattr(ai, 'status') else {}
        warm = s.get('model_warm', bool(getattr(ai, 'pnl_model', None)))
        await update.message.reply_text(
            "AI Status: {}\nBuffer: {} | LastTrainN: {} | Retrains: {}\nBaselineMAE: {} | LastPredict: {}ms".format(
                "Warm" if warm else "Cold (Math Floor active)",
                s.get('buffer_size', 0), s.get('last_train_n', 0), s.get('retrain_count', 0),
                s.get('baseline_mae', 0.0), s.get('last_predict_ms', 0.0)
            ),
            parse_mode="HTML",
        )

    async def _shadow_stats(self, update, context):
        # Aggregates rejected-signal counts + hypothetical win-rates per reason.
        # If any reason has >55% win-rate, the corresponding gate is over-filtering.
        try:
            rows = self.coord.db.shadow_stats(hours=24)
        except Exception as e:
            await update.message.reply_text(f"shadow_stats error: {e}")
            return
        if not rows:
            await update.message.reply_text("No shadow signals in the last 24h.")
            return
        lines = ["<b>Shadow signal stats (24h)</b>",
                 "reason | total | resolved | wr% | avg_pnl%"]
        for r in rows:
            flag = " (over-filter?)" if r['resolved'] >= 10 and r['win_rate_pct'] > 55 else ""
            lines.append(f"{r['reason']} | {r['total']} | {r['resolved']} | {r['win_rate_pct']} | {r['avg_pnl_pct']}{flag}")
        await update.message.reply_text("\n".join(lines), parse_mode="HTML")

    async def _stats(self, update, context):
        # Performance ratios (Sharpe/Sortino/Calmar) — provided via dashboard helper if present.
        s = self.coord.get_status().get('risk', {})
        ratios = {}
        try:
            if hasattr(self.coord, 'performance_ratios'):
                ratios = self.coord.performance_ratios()
        except Exception:
            ratios = {}
        msg = (
            f"<b>Performance</b>\n"
            f"Balance: ${s.get('balance', 0):,.2f} | PF: {s.get('profit_factor', 0):.2f}\n"
            f"WR: {s.get('win_rate', 0):.1f}% | DD: {s.get('drawdown_pct', 0):.2f}%\n"
            f"Sharpe: {ratios.get('sharpe', 0):.2f} | Sortino: {ratios.get('sortino', 0):.2f} | Calmar: {ratios.get('calmar', 0):.2f}"
        )
        await update.message.reply_text(msg, parse_mode="HTML")

    def _send(self, text):
        if self.enabled: self._out_queue.put(text)

    def notify_entry(self, sym, size, entry, tp, sl, reg):
        self._send(f"🟢 <b>ENTRY</b> {sym}\nSize: ${size:.2f} @ {entry:.4f}\nTP: {tp:.4f} | SL: {sl:.4f}")

    def notify_exit(self, sym, reason, pnl, pct, hold):
        e = "🟢" if pnl > 0 else "🔴"
        self._send(f"{e} <b>EXIT</b> {sym} ({reason})\nPnL: ${pnl:+.2f} ({pct:+.2f}%)")