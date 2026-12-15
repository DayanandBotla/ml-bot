# Sahi ML Intraday Trading Bot (LightGBM + FastAPI Live UI)

Production-structured Python intraday trading bot combining **calibrated LightGBM signal scoring**, **strict execution discipline**, **official Sahi Trade API (`sahiapi`)**, and a **real-time WebSocket browser dashboard**.

> **Status (Dec 2026 audit fixes):** PAPER is the default mode, the dashboard requires `BOT_UI_PASSWORD`,
> LIVE requires `BOT_CONFIRM_LIVE=I_UNDERSTAND_REAL_ORDERS`, and PAPER/LIVE refuse synthetic or
> wrong-instrument models. No profitability has been demonstrated on real data. VPS deploy steps:
> [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md). Every scored bar is journalled to `logs/signals_<mode>_<date>.csv`.

---

## Project Architecture

```text
sahi_ml_intraday_bot/
├── .env.example                 # Copy to .env and configure Sahi credentials & risk rules
├── .gitignore                   # Keeps secrets, venv, and local logs out of Git
├── requirements.txt             # Python dependencies
├── run_setup_and_start.ps1      # One-click PowerShell setup, model train, pytest & UI launch
├── bot/
│   ├── config.py                # Immutable defaults + .env loader + UI risk parameters
│   ├── features.py              # Single shared zero-lookahead feature engine (train == live)
│   ├── candle_aggregator.py     # Exact N-min candle builder from ticks (zero repainting)
│   ├── train_model.py           # Triple-barrier labeler + purged walk-forward LightGBM trainer
│   ├── sahi_broker.py           # Official Sahi SDK adapter (paise/tick-size safe) + SahiFeed WS + Simulator
│   ├── execution_engine.py      # Async-locked risk engine (server-side SL, breakeven lock, trailing SL, kill switch)
│   └── main.py                  # FastAPI backend + native WebSocket UI broadcaster
├── web/
│   └── index.html               # Clean grid-based dark dashboard with self-elevated cards
├── data/
│   └── sample_5m.csv            # Pre-generated 35-day sample 5m dataset for immediate demo
├── scripts/
│   └── generate_sample_data.py  # Regenerates synthetic 5-min CSV for testing
└── tests/
    └── test_bot.py              # Automated unit tests (zero-lookahead, paise snapping, discipline rules)
```

---

## Quick Start in Antigravity IDE (Windows PowerShell)

1. Extract `sahi_ml_intraday_bot.zip` and open the **`sahi_ml_intraday_bot`** folder in Antigravity IDE.
2. Open the integrated PowerShell terminal and run the one-click script:
   ```powershell
   .\run_setup_and_start.ps1
   ```
   *(Or run manually step-by-step:)*
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   Copy-Item .env.example .env
   python -m bot.train_model --csv data/sample_5m.csv
   pytest -v
   uvicorn bot.main:app --host 127.0.0.1 --port 8000
   ```
3. Open **`http://127.0.0.1:8000`** in your browser.

---

## Switching from Simulator to Real Sahi Broker

1. **Create API Key:** In Sahi Web, go to **Profile → API Dashboard → Create API key**.
   - Use **TOTP** for unattended daily login (save the 2FA Setup Key in `SAHI_TOTP_SECRET`), or **Regular** (leave `SAHI_TOTP_SECRET` blank and approve daily in Sahi Dashboard).
2. **Train on Your Real Historical Data:**
   Export your historical 1m/5m CSV (`datetime,open,high,low,close,volume`) and run:
   ```powershell
   python -m bot.train_model --csv data/your_real_5m_data.csv
   ```
   Review the 5 out-of-sample walk-forward folds printed in the terminal and shown in the dashboard.
3. **Start in `PAPER` Mode First (No Static IP Needed):**
   Update `.env`:
   ```env
   BOT_MODE=PAPER
   SAHI_KEY_ID=pk_...
   SAHI_SECRET=sahi_sk_...
   SAHI_EXCHANGE_SEGMENT=NFO
   SAHI_SYMBOL=NIFTY29DEC26C24500
   SAHI_QTY=65
   ```
   This connects to **real Sahi live WebSocket quotes** while simulating order fills locally.
4. **Go `LIVE` Only After Forward Verification:**
   Register your **static IP** in Sahi (mandatory for live order placement/modify/cancel), then set `BOT_MODE=LIVE` in `.env`.

---

## Built-In Safety & Discipline Controls
* **Sahi Paise & Tick-Size Enforcement:** `to_paise()` snaps all trigger prices to exchange tick size before sending integer paise to Sahi.
* **Fill Verification:** Confirms order execution and average fill price via `get_order_detail()` / `get_trade_list_for_order()`.
* **Mandatory Broker-Side Stop-Loss:** Immediately places an `SL-MKT` order on Sahi after entry fill; triggers an emergency market exit + Kill Switch if SL placement fails.
* **Profit Lock & Trailing SL:** Automatically moves SL to breakeven+buffer and trails behind favorable highs/lows with rate-limit protection.
* **Hard Guardrails:** Daily loss cap, max trades/day, consecutive-loss circuit breaker, post-loss cooldown, EOD square-off (`15:15 IST`), and instant one-click Kill Switch.
