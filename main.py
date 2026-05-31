import os, sys, signal, logging
os.environ['PYTHONUNBUFFERED'] = '1'
from master_coordinator import MasterCoordinator

def setup_logging():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler('v44d_bot.log', mode='a')])
    for n in ['urllib3', 'ccxt', 'asyncio', 'httpx', 'telegram', 'werkzeug']:
        logging.getLogger(n).setLevel(logging.WARNING)

def main():
    setup_logging()
    bot = MasterCoordinator()
    def shutdown(s, f): bot.stop(); sys.exit(0)
    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)
    
    # Start Dashboard
    try:
        from dashboard import BotDashboard
        dash = BotDashboard(bot.risk_manager, bot)
        dash.start()
    except Exception as e:
        logging.error(f"Dashboard failed: {e}")

    try: bot.run()
    except KeyboardInterrupt: pass
    finally: bot.stop()

if __name__ == "__main__":
    main()