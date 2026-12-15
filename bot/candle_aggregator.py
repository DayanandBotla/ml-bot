from __future__ import annotations

from datetime import datetime, time as dt_time, timedelta
from typing import Optional
import pandas as pd


class LiveCandleAggregator:
    """
    Aggregates raw broker ticks into exact N-minute OHLCV candles.
    - Converts cumulative `volume_today` (as sent by Sahi quote ticks) into accurate bar volume.
    - Emits a DataFrame strictly when a candle CLOSES (zero intra-candle repainting).
    - Supports preloading warm-up history bars on startup.
    """

    def __init__(self, timeframe_minutes: int = 5, max_bars: int = 240, flush_grace_sec: float = 0.0):
        self.tf = timeframe_minutes
        self.max_bars = max_bars
        # M7: wait this long past the bucket boundary before closing a quiet bar, so late ticks still land in it
        self.flush_grace_sec = max(0.0, float(flush_grace_sec))
        # M10: the first bar after a (re)start may have missed ticks from before the process came up
        self._seen_first_live_bar = False
        # Exchange session (e.g. 09:15-15:30). When set, ticks/bars outside it are ignored: the model is trained
        # on market-hours candles only, and flat pre/post-market bars distort RSI, EMAs and breakout features.
        self.session: Optional[tuple[dt_time, dt_time]] = None
        self.history: list[dict] = []
        self.current_bar: Optional[dict] = None
        self._last_cum_volume: Optional[float] = None
        self._last_day: Optional[object] = None

    def in_session(self, ts: datetime) -> bool:
        if self.session is None:
            return True
        start, end = self.session
        return start <= ts.time() < end

    def _bucket(self, ts: datetime) -> datetime:
        minute = (ts.minute // self.tf) * self.tf
        return ts.replace(minute=minute, second=0, microsecond=0)

    def preload_history(self, df: pd.DataFrame) -> int:
        """Load historical closed OHLCV bars for instant indicator warm-up."""
        if df is None or df.empty:
            return 0
        df_sorted = df.sort_index()
        if self.session is not None:
            df_sorted = df_sorted[[self.in_session(t) for t in df_sorted.index]]
        df_sorted = df_sorted.tail(self.max_bars)
        self.history = [
            {
                "datetime": idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
            }
            for idx, row in df_sorted.iterrows()
        ]
        self.current_bar = None
        return len(self.history)

    def compute_volume_delta(self, ts: datetime, volume_today: Optional[float], fallback_delta: float = 0.0) -> float:
        """Safely converts Sahi's cumulative `volume_today` into incremental tick volume."""
        if volume_today is None:
            return max(0.0, fallback_delta)
        cur_day = ts.date()
        if self._last_day != cur_day or self._last_cum_volume is None:
            self._last_day = cur_day
            self._last_cum_volume = float(volume_today)
            return max(0.0, fallback_delta)
        delta = max(0.0, float(volume_today) - self._last_cum_volume)
        self._last_cum_volume = float(volume_today)
        return delta

    def add_tick(self, ts: datetime, price: float, volume_delta: float = 0.0) -> Optional[pd.DataFrame]:
        """
        Process a live tick.
        Returns a DataFrame of CLOSED candles ONLY on the exact tick that starts a new bar;
        otherwise returns None.
        """
        if not self.in_session(ts):
            return None
        bucket = self._bucket(ts)
        closed_df: Optional[pd.DataFrame] = None

        if self.current_bar is None:
            if self.history and bucket <= self.history[-1]["datetime"]:
                return None
            self.current_bar = {
                "datetime": bucket,
                "open": float(price),
                "high": float(price),
                "low": float(price),
                "close": float(price),
                "volume": max(0.0, float(volume_delta)),
            }
            if not self._seen_first_live_bar:
                # M10: started mid-bucket -> open/high/low before the first tick are unknown
                self._seen_first_live_bar = True
                if ts > bucket:
                    self.current_bar["partial"] = True
        elif bucket > self.current_bar["datetime"]:
            if not self.history or self.history[-1]["datetime"] < self.current_bar["datetime"]:
                self.history.append(self.current_bar)
                self.history = self.history[-self.max_bars :]
            closed_df = self.history_df()

            self.current_bar = {
                "datetime": bucket,
                "open": float(price),
                "high": float(price),
                "low": float(price),
                "close": float(price),
                "volume": max(0.0, float(volume_delta)),
            }
        elif bucket == self.current_bar["datetime"]:
            self.current_bar["high"] = max(self.current_bar["high"], float(price))
            self.current_bar["low"] = min(self.current_bar["low"], float(price))
            self.current_bar["close"] = float(price)
            self.current_bar["volume"] += max(0.0, float(volume_delta))

        return closed_df

    def flush_if_due(self, now_ts: datetime) -> Optional[pd.DataFrame]:
        """Close the forming candle once wall-clock time crosses into the next bucket (quiet-bar protection)."""
        if self.current_bar is None:
            return None
        if self._bucket(now_ts - timedelta(seconds=self.flush_grace_sec)) <= self.current_bar["datetime"]:
            return None
        if not self.history or self.history[-1]["datetime"] < self.current_bar["datetime"]:
            self.history.append(self.current_bar)
            self.history = self.history[-self.max_bars :]
        self.current_bar = None
        return self.history_df()

    def last_closed_is_partial(self) -> bool:
        """M10: True when the newest closed bar was built from an incomplete set of ticks."""
        return bool(self.history and self.history[-1].get("partial"))

    def merge_history(self, df: pd.DataFrame, before: Optional[datetime] = None) -> int:
        """
        H10: overwrite/insert closed bars with broker REST candles (the source the model was trained on).
        Only bars strictly earlier than `before` (default: the forming bar) are touched. Returns bars changed.
        """
        if df is None or df.empty:
            return 0
        cutoff = before
        if cutoff is None and self.current_bar is not None:
            cutoff = self.current_bar["datetime"]
        by_ts = {b["datetime"]: b for b in self.history}
        changed = 0
        for idx, row in df.sort_index().iterrows():
            ts = idx.to_pydatetime() if hasattr(idx, "to_pydatetime") else idx
            if cutoff is not None and ts >= cutoff:
                continue
            if not self.in_session(ts):
                continue
            bar = {
                "datetime": ts,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row.get("volume", 0.0)),
            }
            old = by_ts.get(ts)
            if old is None or any(abs(old[k] - bar[k]) > 1e-9 for k in ("open", "high", "low", "close")) or old.get("partial"):
                changed += 1
            by_ts[ts] = bar
        self.history = [by_ts[k] for k in sorted(by_ts)][-self.max_bars :]
        return changed

    def history_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.history).drop(columns=["partial"], errors="ignore").set_index("datetime")

    def get_recent_candles(self, limit: int = 40) -> list[dict]:
        """Returns recent closed bars + live forming bar for UI chart rendering."""
        bars = list(self.history[-limit:])
        if self.current_bar is not None:
            bars.append(self.current_bar)
        return [
            {
                "t": b["datetime"].strftime("%H:%M"),
                "o": round(b["open"], 2),
                "h": round(b["high"], 2),
                "l": round(b["low"], 2),
                "c": round(b["close"], 2),
                "v": round(b["volume"], 1),
            }
            for b in bars
        ]
