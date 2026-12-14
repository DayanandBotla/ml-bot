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
    Write-Host "Created .env from .env.example (BOT_MODE=PAPER; this script runs SIMULATOR for the local demo)." -ForegroundColor Yellow
}

if (-not (Test-Path "data\sample_5m.csv")) {
    python scripts\generate_sample_data.py
}

if (-not (Test-Path "artifacts\lgbm_long.joblib")) {
    Write-Host "Training DEMO models on SYNTHETIC sample data (SIMULATOR only; PAPER/LIVE will refuse them)..." -ForegroundColor Yellow
    python -m bot.train_model --csv data\sample_5m.csv --synthetic
}

Write-Host "Running automated safety & zero-lookahead tests..." -ForegroundColor Cyan
pytest -v

Write-Host "`nStarting local SIMULATOR dashboard at http://127.0.0.1:8000 (no login, localhost only)..." -ForegroundColor Green
$env:BOT_MODE = "SIMULATOR"
$env:BOT_ALLOW_NO_AUTH = "true"
uvicorn bot.main:app --host 127.0.0.1 --port 8000
