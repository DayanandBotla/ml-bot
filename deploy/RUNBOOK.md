# VPS deploy runbook: PAPER mode at https://ml.dailypooja.online

Target: Ubuntu/Debian VPS with nginx already installed, app on `127.0.0.1:8001`, PAPER mode (no real orders).
Paths below assume `/opt/ml-bot` and a Linux user `deploy`; change them if your VPS differs.

## 0. Before you start (read-only checks)

```bash
dig +short ml.dailypooja.online          # must print the VPS public IP
curl -s ifconfig.me; echo                # the VPS public IP, for comparison
sudo ss -ltnp | grep -E ':8001|:80 |:443 ' # 8001 must be free (or change the port in the service + nginx file)
ls /etc/nginx/sites-enabled/             # do not overwrite an existing site for this host
systemctl list-units --type=service | grep -i -E 'bot|uvicorn'   # anything already running?
```

## 1. Code

```bash
sudo mkdir -p /opt/ml-bot && sudo chown "$USER" /opt/ml-bot
git clone https://github.com/DayanandBotla/ml-bot.git /opt/ml-bot    # or: cd /opt/ml-bot && git fetch origin
cd /opt/ml-bot
git checkout claude/project-thread-sxk1y2                           # after merge: git checkout main && git pull
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q    # must pass; tests ignore .env and write logs to a temp dir, so this is safe on a live install
```

## 2. Environment (`/opt/ml-bot/.env`, never committed)

```bash
cp -n .env.example .env && chmod 600 .env
```

Edit `.env` and set at least:

| Key | Value |
|---|---|
| `BOT_MODE` | `PAPER` |
| `BOT_CONFIRM_LIVE` | empty (LIVE is refused without `I_UNDERSTAND_REAL_ORDERS`) |
| `SAHI_KEY_ID`, `SAHI_SECRET`, `SAHI_TOTP_SECRET` | your Sahi API credentials (PAPER still reads live data) |
| `BOT_UI_USER` | your login name |
| `BOT_UI_PASSWORD` | a long random password: `openssl rand -base64 24` |
| `BOT_ALLOW_NO_AUTH` | `false` |
| `TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` | optional, for ERROR alerts |

## 3. Model (PAPER refuses synthetic or wrong-instrument models)

Without a model trained on real NIFTY 50 spot data the bot runs, shows the dashboard, journals nothing to trade on, and stays PAUSED. To train:

```bash
.venv/bin/python scripts/fetch_sahi_history.py --symbol "NIFTY 50" --segment NSE --days 365 --size 5m --out data/nifty50_spot_5m.csv
.venv/bin/python -m bot.train_model --csv data/nifty50_spot_5m.csv --instrument "NIFTY 50"
```

Read the printed holdout metrics. Fewer than ~100 holdout trades means the result is not statistically meaningful.

## 4. systemd

```bash
sed -e "s#<USER>#$USER#" -e "s#/opt/sahi_ml_intraday_bot#/opt/ml-bot#g" deploy/sahi-ml-bot.service | sudo tee /etc/systemd/system/ml-bot.service
sudo systemctl daemon-reload
sudo systemctl enable --now ml-bot
sudo systemctl status ml-bot --no-pager
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8001/api/state             # 401 = auth is on
curl -s -u "$BOT_UI_USER:$BOT_UI_PASSWORD" http://127.0.0.1:8001/api/state | head -c 300; echo
```

## 5. nginx + HTTPS

```bash
sudo cp deploy/nginx-ml.dailypooja.online.conf /etc/nginx/sites-available/ml.dailypooja.online
sudo ln -s /etc/nginx/sites-available/ml.dailypooja.online /etc/nginx/sites-enabled/
sudo nginx -t && sudo systemctl reload nginx
sudo apt-get install -y certbot python3-certbot-nginx     # if certbot is missing
sudo certbot --nginx -d ml.dailypooja.online --redirect
```

## 6. Verify

```bash
curl -s -o /dev/null -w '%{http_code}\n' https://ml.dailypooja.online/api/state      # 401
curl -s -u 'USER:PASS' https://ml.dailypooja.online/api/state | grep -o '"mode":"[A-Z]*"'   # "mode":"PAPER"
journalctl -u ml-bot -n 50 --no-pager
```

Open https://ml.dailypooja.online in a browser, log in, and check the header shows **PAPER**.
Files to watch during market hours: `logs/signals_paper_<date>.csv` (every scored bar) and `logs/paper_trades_<date>.csv`.

## Update / rollback

```bash
cd /opt/ml-bot && git fetch origin && git checkout <branch-or-commit> && .venv/bin/pip install -r requirements.txt && sudo systemctl restart ml-bot
```

State is kept in `logs/engine_state_paper.json`; it only restores within the same trading day.
