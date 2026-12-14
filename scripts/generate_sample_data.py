from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
import pandas as pd


def generate_sample_csv(output_path: str = "data/sample_5m.csv", days: int = 35) -> Path:
    rng = np.random.default_rng(42)
    rows = []
    start_day = datetime(2026, 9, 1, 9, 15)
    price = 180.0

    day_count = 0
    cur_day = start_day
    while day_count < days:
        if cur_day.weekday() >= 5:
            cur_day += timedelta(days=1)
            continue

        price = max(60.0, price * (1.0 + rng.normal(0, 0.015)))
        regime = rng.choice([-1, 0, 1])

        for bar in range(74):
            ts = cur_day + timedelta(minutes=5 * bar)
            if bar % 12 == 0:
                regime = rng.choice([-1, 0, 1])

            open_px = price
            drift = regime * 0.0012
            ret = drift + rng.normal(0, 0.0032)
            close_px = max(20.0, open_px * (1.0 + ret))
            wick_up = abs(rng.normal(0, 0.0018)) * open_px
            wick_dn = abs(rng.normal(0, 0.0018)) * open_px
            high_px = max(open_px, close_px) + wick_up
            low_px = max(10.0, min(open_px, close_px) - wick_dn)

            u_shape = 1.6 if (bar < 8 or bar > 64) else 1.0
            vol = int(max(500, rng.normal(12000 * u_shape * (1.0 + abs(ret) * 80), 3000)))

            rows.append(
                {
                    "datetime": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "open": round(open_px, 2),
                    "high": round(high_px, 2),
                    "low": round(low_px, 2),
                    "close": round(close_px, 2),
                    "volume": vol,
                }
            )
            price = close_px

        day_count += 1
        cur_day += timedelta(days=1)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    Path(str(out) + ".meta.json").write_text(
        json.dumps({"synthetic": True, "source": "SYNTHETIC", "instrument": "SYNTHETIC"}, indent=2), encoding="utf-8"
    )
    print(f"Generated {len(rows)} 5-min bars -> {out}")
    return out


if __name__ == "__main__":
    generate_sample_csv()
