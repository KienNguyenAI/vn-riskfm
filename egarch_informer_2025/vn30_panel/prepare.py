"""Prepare VN30 constituent stock panel, 16+2 RG-ResMoE features, 22-day sequences, and rolling windows.

Strict leakage controls:
- Master calendar = VN30 index trading days (HOSE calendar, excludes 2 HOSE outage days).
- Zero-volume or missing-price days are masked as NaN; 5-day forward target is strictly on
  consecutive VN calendar sessions t+1..t+5 (never stretched to stock-specific trading days).
- US VIX is strictly lagged so vix_date < vn_date (US close known before VN session).
- Rolling windows: 504 dev days (428 train + 76 val) / 63 test days, with label_end recorded
  so every boundary enforces label_end < boundary_date.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "vn30_panel_runs"
DEST = Path(__file__).resolve().parent / "results"
OUT.mkdir(parents=True, exist_ok=True)
DEST.mkdir(parents=True, exist_ok=True)

TARGET = "target_fwd_vol_5"
BETA_WINDOW = 120
N_LAGS = 10
SEQ_LEN = 22
DEV_DAYS = 504
TRAIN_DAYS = 428
STEP_DAYS = 63


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def main():
    stocks = pd.read_csv(RAW / "vn30_stocks_ohlcv.csv", parse_dates=["date"])
    idx = pd.read_csv(RAW / "vn30_index.csv", parse_dates=["date"]).sort_values("date")
    vix_raw = pd.read_csv(RAW / "vix.csv", parse_dates=["date"]).sort_values("date")
    vix_s = vix_raw.set_index("date")["adj_close"].dropna()
    assert vix_s.index.is_unique and vix_s.index.is_monotonic_increasing

    cal = pd.DatetimeIndex(sorted(idx["date"].unique()))
    cal_pos = pd.Series(np.arange(len(cal)), index=cal)

    # Strict causal VIX mapping onto VN trading calendar: vix_date < vn_date
    vix_idx = vix_s.index.searchsorted(cal, side="left") - 1
    assert (vix_idx >= 0).all(), "VIX history must start before first VN trading day"
    vix_dates = vix_s.index[vix_idx]
    assert (vix_dates < cal).all(), "VIX lookahead detected!"
    vix_on_cal = pd.Series(vix_s.values[vix_idx], index=cal, name="vix")
    vix_date_on_cal = pd.Series(vix_dates, index=cal, name="vix_date")

    stats = dict(
        raw_rows=int(len(stocks)),
        raw_tickers=int(stocks["code"].nunique()),
        vn_calendar_days=int(len(cal)),
        vn_calendar_start=str(cal.min().date()),
        vn_calendar_end=str(cal.max().date()),
        rows_outside_vn_cal=int((~stocks["date"].isin(cal)).sum()),
        zero_vol_rows=int((stocks["volume"] == 0).sum()),
        nonpos_adj_close=int((stocks["adj_close"] <= 0).sum()),
    )

    frames = []
    # Keep per-ticker calendar-aligned series for sequence & EGARCH extraction
    aligned_returns = {}
    for code, g in stocks.sort_values(["code", "date"]).groupby("code", sort=True):
        g = g[g["date"].isin(cal)].set_index("date").sort_index()
        first, last = g.index.min(), g.index.max()
        span = cal[(cal >= first) & (cal <= last)]
        a = g.reindex(span)

        # Mask zero-volume or non-positive prices as NaN (no forward-fill)
        bad = a["adj_close"].isna() | (a["adj_close"] <= 0) | a["volume"].isna() | (a["volume"] <= 0)
        adj_close = a["adj_close"].mask(bad)
        close = a["close"].mask(bad)

        log_ret = np.log(adj_close).diff()
        aligned_returns[code] = log_ret

        df = pd.DataFrame(index=span)
        df.index.name = "Date"
        df["ticker"] = code
        df["log_ret"] = log_ret
        df["vol_5"] = log_ret.rolling(5).std(ddof=1) * np.sqrt(252)
        df["vol_20"] = log_ret.rolling(20).std(ddof=1) * np.sqrt(252)
        df["vol_60"] = log_ret.rolling(60).std(ddof=1) * np.sqrt(252)
        df["ret_5"] = log_ret.rolling(5).sum()
        df["ret_20"] = log_ret.rolling(20).sum()
        df["rsi_14"] = rsi(close, 14)

        for k in range(1, N_LAGS + 1):
            df[f"ret_lag_{k}"] = log_ret.shift(k - 1)

        # Require finite 22-day return history for neural/tree models
        df["seq22_ok"] = log_ret.notna().rolling(SEQ_LEN).sum() == SEQ_LEN

        # Forward 5-session volatility strictly on consecutive VN calendar sessions t+1..t+5
        fwd = log_ret.shift(-1).rolling(5).std(ddof=1).shift(-4) * np.sqrt(252)
        df[TARGET] = fwd
        df["fwd_ret_1"] = log_ret.shift(-1)

        # Exact calendar date of t+5 (label_end)
        pos = cal_pos.loc[span].values
        end_pos = pos + 5
        label_end = np.where(end_pos < len(cal), cal.values[np.minimum(end_pos, len(cal) - 1)], np.datetime64("NaT"))
        df["label_end"] = label_end
        df["vix"] = vix_on_cal.loc[span].values
        df["vix_date"] = vix_date_on_cal.loc[span].values

        frames.append(df.reset_index())

    full = pd.concat(frames, ignore_index=True)
    stats["calendar_span_rows"] = int(len(full))

    # Cross-sectional market return on all valid daily returns before dropping warmup rows
    mkt_ret = full.groupby("Date")["log_ret"].mean().rename("market_ret").sort_index()
    mkt_vol_20 = (mkt_ret.rolling(20, min_periods=5).std(ddof=1) * np.sqrt(252)).rename("market_vol_20")
    full = full.merge(mkt_ret, on="Date", how="left")
    full = full.merge(mkt_vol_20, on="Date", how="left")

    # Per-ticker rolling CAPM beta (120d) and idiosyncratic vol (20d)
    groups = []
    for code, g in full.groupby("ticker", sort=False):
        g = g.sort_values("Date").copy()
        cov = g["log_ret"].rolling(BETA_WINDOW, min_periods=21).cov(g["market_ret"])
        var = g["market_ret"].rolling(BETA_WINDOW, min_periods=21).var()
        beta = (cov / var.replace(0, np.nan)).clip(-5.0, 5.0)
        g["beta"] = beta
        g["idio_ret"] = g["log_ret"] - beta * g["market_ret"]
        g["idio_vol_20"] = g["idio_ret"].rolling(20, min_periods=5).std(ddof=1) * np.sqrt(252)
        groups.append(g)
    panel = pd.concat(groups, ignore_index=True)

    req_cols = [
        "vol_5", "vol_20", "vol_60", "ret_5", "ret_20", "rsi_14",
        *[f"ret_lag_{k}" for k in range(1, N_LAGS + 1)],
        "beta", "idio_vol_20", "market_vol_20", TARGET, "fwd_ret_1", "label_end", "vix"
    ]
    before_drop = len(panel)
    panel = panel[panel["seq22_ok"] & panel[req_cols].notna().all(axis=1)].copy()
    panel = panel.sort_values(["Date", "ticker"]).reset_index(drop=True)
    stats["rows_dropped_warmup_missing_target"] = int(before_drop - len(panel))
    stats["valid_panel_rows"] = int(len(panel))
    stats["valid_dates"] = int(panel["Date"].nunique())
    stats["valid_tickers"] = int(panel["ticker"].nunique())
    stats["valid_start"] = str(panel["Date"].min().date())
    stats["valid_end"] = str(panel["Date"].max().date())

    assert not panel.duplicated(["Date", "ticker"]).any()
    assert (panel["label_end"] > panel["Date"]).all()
    assert (panel["vix_date"] < panel["Date"]).all()

    # Build 22-day sequence tensor x: [log_ret, |log_ret|, vix]
    x = np.empty((len(panel), SEQ_LEN, 3), dtype=np.float32)
    for code, g in panel.groupby("ticker", sort=False):
        r_s = aligned_returns[code]
        v_s = vix_on_cal.loc[r_s.index]
        idx_arr = r_s.index.get_indexer(g["Date"])
        assert idx_arr.min() >= SEQ_LEN - 1
        seq_idx = idx_arr[:, None] + np.arange(-(SEQ_LEN - 1), 1)
        ret_seq = r_s.values[seq_idx]
        vix_seq = v_s.values[seq_idx]
        np.testing.assert_allclose(ret_seq[:, -1], g["log_ret"].values, atol=1e-12)
        # Verify forward target matches raw calendar returns
        fwd_idx = idx_arr[:, None] + np.arange(1, 6)
        fwd_check = r_s.values[fwd_idx].std(axis=1, ddof=1) * np.sqrt(252)
        np.testing.assert_allclose(fwd_check, g[TARGET].values, atol=1e-6)
        x[g.index.values] = np.stack([ret_seq, np.abs(ret_seq), vix_seq], axis=2)

    assert np.isfinite(x).all()

    # Rolling 504/63 windows on valid panel dates
    dates = np.sort(panel["Date"].unique())
    cuts = dates[DEV_DAYS::STEP_DAYS]
    win_rows = []
    daily_counts = panel.groupby("Date")["ticker"].nunique()
    for j, (cut, end) in enumerate(zip(cuts, cuts[1:])):
        start = dates[j * STEP_DAYS]
        val_start = dates[j * STEP_DAYS + TRAIN_DAYS]
        tr_mask = (panel["Date"] >= start) & (panel["label_end"] < val_start)
        va_mask = (panel["Date"] >= val_start) & (panel["label_end"] < cut)
        tr_full_mask = (panel["Date"] >= start) & (panel["label_end"] < cut)
        te_mask = (panel["Date"] >= cut) & (panel["Date"] < end)
        te_dates = np.sort(panel.loc[te_mask, "Date"].unique())
        ic_days = int((daily_counts.loc[te_dates] >= 20).sum())
        win_rows.append(dict(
            block=j,
            start=pd.Timestamp(start).strftime("%Y-%m-%d"),
            val_start=pd.Timestamp(val_start).strftime("%Y-%m-%d"),
            cut=pd.Timestamp(cut).strftime("%Y-%m-%d"),
            end=pd.Timestamp(te_dates[-1]).strftime("%Y-%m-%d"),
            next_cut=pd.Timestamp(end).strftime("%Y-%m-%d"),
            n_train=int(tr_mask.sum()),
            n_val=int(va_mask.sum()),
            n_train_full=int(tr_full_mask.sum()),
            n_test=int(te_mask.sum()),
            test_days=int(len(te_dates)),
            ic_eligible_days=ic_days,
            min_tickers_test=int(daily_counts.loc[te_dates].min()),
            max_tickers_test=int(daily_counts.loc[te_dates].max()),
        ))
    windows_df = pd.DataFrame(win_rows)
    stats["n_windows"] = int(len(windows_df))
    stats["test_start"] = windows_df["cut"].iloc[0]
    stats["test_end"] = windows_df["end"].iloc[-1]
    stats["total_test_rows"] = int(windows_df["n_test"].sum())
    stats["total_test_days"] = int(windows_df["test_days"].sum())
    stats["total_ic_eligible_days"] = int(windows_df["ic_eligible_days"].sum())

    # Save panel, sequences, windows, stats
    panel.drop(columns=["seq22_ok"]).to_parquet(OUT / "panel.parquet", index=False)
    np.save(OUT / "x.npy", x)
    windows_df.to_csv(DEST / "windows_schedule.csv", index=False)
    (DEST / "data_summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Also save aligned calendar returns for EGARCH fitting
    ret_df = pd.DataFrame(aligned_returns)
    ret_df.to_parquet(OUT / "aligned_returns.parquet")

    print("=== VN30 Panel Preparation Summary ===")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("\n--- First 5 and last 5 windows ---")
    print(pd.concat([windows_df.head(5), windows_df.tail(5)]).to_string(index=False))
    print("\n--- Windows with ic_eligible_days < 63 ---")
    print(windows_df[windows_df["ic_eligible_days"] < 63][["block", "cut", "end", "test_days", "ic_eligible_days", "min_tickers_test", "max_tickers_test"]].to_string(index=False))


if __name__ == "__main__":
    main()
