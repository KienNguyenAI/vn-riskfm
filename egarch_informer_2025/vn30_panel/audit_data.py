"""Step 1: Audit local VN30 constituent stock data against the VN trading calendar."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DEST = Path(__file__).resolve().parent / "results"
DEST.mkdir(parents=True, exist_ok=True)


def main():
    const = pd.read_csv(RAW / "vn30_constituents.csv")
    stocks = pd.read_csv(RAW / "vn30_stocks_ohlcv.csv", parse_dates=["date"])
    idx = pd.read_csv(RAW / "vn30_index.csv", parse_dates=["date"]).sort_values("date")
    vix = pd.read_csv(RAW / "vix.csv", parse_dates=["date"]).sort_values("date")

    cal = pd.DatetimeIndex(sorted(idx["date"].unique()))
    stock_dates = pd.DatetimeIndex(sorted(stocks["date"].unique()))
    extra_stock_dates = stock_dates.difference(cal)
    missing_from_stocks = cal.difference(stock_dates)

    print(f"Constituents snapshot: {len(const)} tickers (as_of={const['as_of'].unique().tolist()})")
    print(f"VN30 index calendar: {len(cal)} days ({cal.min().date()} -> {cal.max().date()})")
    print(f"Stocks OHLCV: {len(stocks)} rows, {stocks['code'].nunique()} tickers, {len(stock_dates)} unique dates ({stock_dates.min().date()} -> {stock_dates.max().date()})")
    print(f"Dates in stocks but not VN30 index: {len(extra_stock_dates)} | in VN30 index but not stocks: {len(missing_from_stocks)}")
    print(f"Duplicates (code, date): {stocks.duplicated(['code', 'date']).sum()}")
    print(f"Missing adj_close: {stocks['adj_close'].isna().sum()}, <=0: {(stocks['adj_close'] <= 0).sum()}")
    print(f"Missing close: {stocks['close'].isna().sum()}, <=0: {(stocks['close'] <= 0).sum()}")
    print(f"Zero volume rows: {(stocks['volume'] == 0).sum()}, zero (volume+pt_volume): {((stocks['volume'].fillna(0) + stocks['pt_volume'].fillna(0)) == 0).sum()}")
    print(f"VIX range: {vix['date'].min().date()} -> {vix['date'].max().date()} ({len(vix)} rows, adj_close na={vix['adj_close'].isna().sum()})")

    # Use union of VN30 index calendar & stock dates within stock range as master VN trading calendar
    master_cal = pd.DatetimeIndex(sorted(cal.union(stock_dates)))
    master_cal = master_cal[(master_cal >= stock_dates.min()) & (master_cal <= stock_dates.max())]
    print(f"Master VN calendar (clipped to stock span): {len(master_cal)} days ({master_cal.min().date()} -> {master_cal.max().date()})")

    rows = []
    anomalies = []
    for code, g in stocks.sort_values(["code", "date"]).groupby("code"):
        g = g.set_index("date")
        first, last = g.index.min(), g.index.max()
        span = master_cal[(master_cal >= first) & (master_cal <= last)]
        missing_days = len(span.difference(g.index))
        zero_vol = int((g["volume"] == 0).sum())
        zero_total_vol = int(((g["volume"].fillna(0) + g["pt_volume"].fillna(0)) == 0).sum())

        # Reindex to master calendar within active span to check strict calendar returns
        aligned = g.reindex(span)
        valid_adj = aligned["adj_close"].where((aligned["adj_close"] > 0) & (aligned["volume"] > 0))
        log_ret = np.log(valid_adj).diff()
        # Check extreme single-day log returns (> 15% or > 25%)
        gt15 = int((log_ret.abs() > 0.15).sum())
        gt25 = int((log_ret.abs() > 0.25).sum())
        max_abs_ret = float(log_ret.abs().max()) if log_ret.notna().any() else np.nan
        max_ret_date = log_ret.abs().idxmax().strftime("%Y-%m-%d") if log_ret.notna().any() else ""

        if gt15 > 0:
            bad = log_ret[log_ret.abs() > 0.15]
            for dt, val in bad.items():
                anomalies.append(dict(
                    code=code, date=dt.strftime("%Y-%m-%d"), log_ret=round(float(val), 5),
                    adj_close=float(aligned.loc[dt, "adj_close"]),
                    close=float(aligned.loc[dt, "close"]),
                    volume=float(aligned.loc[dt, "volume"]),
                ))

        rows.append(dict(
            code=code,
            first_date=first.strftime("%Y-%m-%d"),
            last_date=last.strftime("%Y-%m-%d"),
            n_rows=len(g),
            span_days=len(span),
            missing_days=missing_days,
            zero_vol=zero_vol,
            zero_total_vol=zero_total_vol,
            abs_ret_gt_15pct=gt15,
            abs_ret_gt_25pct=gt25,
            max_abs_log_ret=round(max_abs_ret, 5) if np.isfinite(max_abs_ret) else np.nan,
            max_ret_date=max_ret_date,
        ))

    audit_df = pd.DataFrame(rows).sort_values("first_date")
    audit_df.to_csv(DEST / "ticker_audit.csv", index=False)
    print("\n--- Per-ticker audit ---")
    print(audit_df.to_string(index=False))

    if anomalies:
        anom_df = pd.DataFrame(anomalies).sort_values(["code", "date"])
        anom_df.to_csv(DEST / "return_anomalies.csv", index=False)
        print(f"\n--- Extreme |log_ret| > 15% ({len(anom_df)} rows) ---")
        print(anom_df.head(30).to_string(index=False))

    # Check daily active ticker count on raw valid prices (volume > 0)
    raw_valid = stocks[(stocks["adj_close"] > 0) & (stocks["volume"] > 0)]
    daily_cnt = raw_valid.groupby("date")["code"].nunique()
    print("\n--- Active valid stocks per date summary ---")
    for thresh in [15, 20, 25, 28, 30]:
        sub = daily_cnt[daily_cnt >= thresh]
        if len(sub):
            print(f"  >= {thresh:2d} stocks: {len(sub):4d} days ({sub.index.min().date()} -> {sub.index.max().date()})")
        else:
            print(f"  >= {thresh:2d} stocks:    0 days")


if __name__ == "__main__":
    main()
