# Sahi ML Intraday Bot — One-Click Windows PowerShell Setup & Launch
$ErrorActionPreference = "Stop"

if (-not (Test-Path ".venv")) {
    Write-Host "Creating Python virtual environment..." -ForegroundColor Cyan
    python -m venv .venv
}

Write-Host "Activating virtual environment..." -ForegroundColor Cyan
& ".\.venv\Scripts\Activate.ps1"

Write-Host "Installing dependencies from requirements.txt..." -ForegroundColor Cyan
pip install -r requirements.txt

if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example (default BOT_MODE=SIMULATOR)." -ForegroundColor Yellow
}

if (-not (Test-Path "data\sample_5m.csv")) {
    python scripts\generate_sample_data.py
}

if (-not (Test-Path "artifacts\lgbm_long.joblib")) {
    Write-Host "Training calibrated walk-forward LightGBM demo models..." -ForegroundColor Cyan
    python -m bot.train_model --csv data\sample_5m.csv
}

Write-Host "Running automated safety & zero-lookahead tests..." -ForegroundColor Cyan
pytest -v

Write-Host "`nStarting Sahi ML Intraday Dashboard at http://127.0.0.1:8000 ..." -ForegroundColor Green
uvicorn bot.main:app --host 127.0.0.1 --port 8000
