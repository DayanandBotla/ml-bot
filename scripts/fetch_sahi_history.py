from __future__ import annotations

import sys
from pathlib import Path as _Path

# Allow `python scripts/fetch_sahi_history.py` from the repo root without PYTHONPATH
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

import argparse
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from bot.config import BotConfig
from bot.sahi_broker import SahiBrokerAdapter, from_paise

IST = ZoneInfo("Asia/Kolkata")


def fetch_history_to_csv(
    symbol: str,
    segment: str,
    days: int = 365,
    size: str = "5m",
    out_csv: str | None = None,
) -> Path:
    cfg = BotConfig()
    cfg.symbol = symbol.upper()
    cfg.exchange_segment = segment.upper()

    adapter = SahiBrokerAdapter(cfg)
    info = adapter._authenticate_sync()
    instrument_id = int(info["instrument_id"])

    now_ist = datetime.now(IST)
    start_ist = now_ist - timedelta(days=days)
    from_ms = int(start_ist.timestamp() * 1000)
    to_ms = int(now_ist.timestamp() * 1000)

    candles = adapter.api.get_candle_history(
        instrument_id=instrument_id,
        size=size,
        from_ms=from_ms,
        to_ms=to_ms,
    )
    if not candles:
        raise ValueError(f"No historical candles returned for {segment}:{symbol} ({size}) over last {days} days.")

    rows = []
    for c in candles:
        ts_ms, o_paise, h_paise, l_paise, c_paise, vol = c[:6]
        dt_ist = datetime.fromtimestamp(ts_ms / 1000.0, tz=IST).replace(tzinfo=None)
        rows.append(
            {
                "datetime": dt_ist.strftime("%Y-%m-%d %H:%M:%S"),
                "open": from_paise(o_paise),
                "high": from_paise(h_paise),
                "low": from_paise(l_paise),
                "close": from_paise(c_paise),
                "volume": int(vol),
            }
        )

    df = pd.DataFrame(rows).drop_duplicates(subset=["datetime"]).sort_values("datetime")
    data_sym = cfg.signal_symbol if cfg.signal_underlying_mode else cfg.symbol
    safe_name = "".join(ch for ch in data_sym.lower() if ch.isalnum())
    out_path = Path(out_csv or f"data/{safe_name}_{size}.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    # Provenance sidecar read by train_model (C5): which instrument this data is, and that it is real.
    meta_instrument = cfg.signal_symbol if cfg.signal_underlying_mode else cfg.symbol
    meta_segment = cfg.signal_exchange_segment if cfg.signal_underlying_mode else cfg.exchange_segment
    Path(str(out_path) + ".meta.json").write_text(
        json.dumps(
            {"synthetic": False, "source": "SAHI", "instrument": meta_instrument, "segment": meta_segment,
             "instrument_id": instrument_id, "size": size, "days": days},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {len(df)} {size} candles for {cfg.exchange_segment}:{cfg.symbol} -> {out_path}")
    return out_path


def main() -> None:
    cfg = BotConfig()
    parser = argparse.ArgumentParser(description="Download historical OHLCV candles from Sahi API to CSV.")
    parser.add_argument("--symbol", default=cfg.symbol, help="Instrument symbol (e.g. RELIANCE or NIFTY29DEC26C24500)")
    parser.add_argument("--segment", default=cfg.exchange_segment, help="Exchange segment (NSE, NFO, BFO, etc.)")
    parser.add_argument("--days", type=int, default=365, help="Lookback calendar days (default: 365; 35 days is far too few to validate a model)")
    parser.add_argument("--size", default=f"{cfg.timeframe_minutes}m", help="Candle size: 1m, 3m, 5m, 15m, 30m, 1h, 1d")
    parser.add_argument("--out", default=None, help="Output CSV path")
    args = parser.parse_args()

    fetch_history_to_csv(
        symbol=args.symbol,
        segment=args.segment,
        days=args.days,
        size=args.size,
        out_csv=args.out,
    )


if __name__ == "__main__":
    main()
