# Edge research, Dec 2026 (research only, no bot behaviour changes)

Data: public NIFTY 50 1-minute candles 2017-04-03 .. 2026-12-15 from github.com/technovusin/nifty50-historical-data
(clone it to /home/user/ext/ or edit the path in build_bars.py), resampled to 5-minute bars.
Option P&L is modelled (Black-Scholes, IV = 1.15 x 20-day realized vol), not replayed from option candles.

Run order: build_bars.py, s1..s10. Splits: walk-forward yearly retraining, test years 2019-2024 = design,
2025-2026 = holdout (run once, s10). Results and conclusions: see the report linked from the project thread.
