"""Step 6: Score all VN30 panel models, run paired Newey-West tests, and generate CSV + HTML reports."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "vn30_panel_runs"
DEST = Path(__file__).resolve().parent / "results"
TARGET = "target_fwd_vol_5"
MIN_IC_STOCKS = 20

SEEDS = [0, 1, 2]
DET_MODELS = ["Persistence", "HAR", "Ridge", "Ridge_state", "EWMA", "EWMA22", "Implied", "EGARCH"]
STOCH_VIX = ["RG-ResMoE", "MLP-S", "MoE_2522", "GRU", "ExtraTrees", "RF", "HistGB", "EGARCH_Informer", "Equal", "Intercept", "Gate3", "Gate4"]
STOCH_NOVIX = ["MoE_noVIX", "GRU_noVIX", "ExtraTrees_noVIX", "RF_noVIX", "HistGB_noVIX", "EGARCH_Informer_noVIX", "Equal3_noVIX", "Intercept3_noVIX", "Gate3_noVIX"]
ALL_MODELS = DET_MODELS + STOCH_VIX + STOCH_NOVIX


def compute_block_daily(df: pd.DataFrame, block_id: int, check_dates: set) -> pd.DataFrame:
    names = [c for c in df.columns if c not in ("Date", "ticker", TARGET)]
    assert np.isfinite(df[names].values).all(), f"Non-finite values in block {block_id}"
    t = df["Date"]
    y = df[TARGET]

    # Daily counts and vectorized Spearman rank correlation
    day_n = df.groupby(t)["ticker"].count()
    r = df[[TARGET] + names].groupby(t).rank()
    c = r - r.groupby(t).transform("mean")
    ss = c.pow(2).groupby(t).sum()
    xy = c[names].mul(c[TARGET], axis=0).groupby(t).sum()
    denom = ss[names].mul(ss[TARGET], axis=0).pow(0.5)
    ic = xy.div(denom.replace(0, np.nan))
    # Mask IC on days with fewer than MIN_IC_STOCKS valid stocks
    ic.loc[day_n < MIN_IC_STOCKS, :] = np.nan

    # Cross-check Spearman IC against scipy.stats.spearmanr on sample dates
    for dt in check_dates:
        if dt in ic.index and day_n.loc[dt] >= MIN_IC_STOCKS:
            sample = df[df["Date"] == dt]
            for k in names:
                ref = spearmanr(sample[TARGET], sample[k]).statistic
                np.testing.assert_allclose(ref, ic.loc[dt, k], atol=1e-9)

    frames = []
    for k in names:
        v = df[k]
        ratio = (y.clip(lower=1e-4) / v.clip(lower=1e-4)) ** 2
        b = pd.DataFrame(dict(
            n=1,
            sy=y,
            sy2=y * y,
            sse=(y - v) ** 2,
            sae=(y - v).abs(),
            sq=ratio - np.log(ratio) - 1.0,
        )).groupby(t).sum()
        b["IC"] = ic[k]
        b["model"] = k
        b["block"] = block_id
        frames.append(b.reset_index())
    return pd.concat(frames, ignore_index=True)


def summarize(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in daily.groupby("model"):
        n = int(g["n"].sum())
        ic_s = g["IC"].dropna()
        ic_mean = float(ic_s.mean()) if len(ic_s) else np.nan
        ic_std = float(ic_s.std(ddof=0)) if len(ic_s) else np.nan
        icir = ic_mean / ic_std if (np.isfinite(ic_std) and ic_std > 0) else np.nan
        sse = float(g["sse"].sum())
        sy = float(g["sy"].sum())
        sy2 = float(g["sy2"].sum())
        sst = sy2 - sy * sy / n
        rows.append(dict(
            model=k,
            n=n,
            days=int(len(g)),
            ic_days=int(len(ic_s)),
            IC=ic_mean,
            RMSE=float(np.sqrt(sse / n)),
            MAE=float(g["sae"].sum() / n),
            R2=float(1.0 - sse / sst) if sst > 0 else np.nan,
            ICIR=icir,
            QLIKE=float(g["sq"].sum() / n),
        ))
    return pd.DataFrame(rows).set_index("model").sort_values("RMSE")


def nw_paired_test(diff: np.ndarray, lag: int = 4):
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    u = diff - diff.mean()
    var = (u @ u + 2.0 * sum((1.0 - i / (lag + 1)) * (u[i:] @ u[:-i]) for i in range(1, lag + 1))) / (n * n)
    se = np.sqrt(max(var, 1e-30))
    tstat = diff.mean() / se
    p = float(2.0 * norm.sf(abs(tstat)))
    return float(diff.mean()), float(se), float(tstat), p, n


def run_paired_suite(daily_all: pd.DataFrame, scope_name: str, pairs: list, bonf_m: int) -> pd.DataFrame:
    rows = []
    for metric, col_fn in [
        ("IC", lambda d: d["IC"]),
        ("MSE", lambda d: d["sse"] / d["n"]),
        ("QLIKE", lambda d: d["sq"] / d["n"]),
    ]:
        tmp = daily_all.assign(val=col_fn(daily_all))
        # Average across seeds per (Date, model)
        piv = tmp.pivot_table(index="Date", columns="model", values="val", aggfunc="mean")
        for lhs, rhs in pairs:
            diff = (piv[lhs] - piv[rhs]).values
            delta, se, tstat, p, n_days = nw_paired_test(diff, lag=4)
            rows.append(dict(
                scope=scope_name,
                metric=metric,
                lhs=lhs,
                rhs=rhs,
                delta=delta,
                se=se,
                tstat=tstat,
                p=p,
                bonferroni=min(1.0, bonf_m * p),
                n_days=n_days,
            ))
    return pd.DataFrame(rows)


def write_html(agg: pd.DataFrame, yearly: pd.DataFrame, tests: pd.DataFrame, meta: dict):
    all_tbl = agg.loc["all"].sort_values("RMSE").reset_index()
    ic20_tbl = agg.loc["ic20_blocks"].sort_values("RMSE").reset_index()
    conf_tbl = agg.loc["2024_2026"].sort_values("RMSE").reset_index()

    def df_to_html(df, float_cols):
        out = df.copy()
        for c in float_cols:
            if c in out.columns:
                out[c] = out[c].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
        return out.to_html(index=False, classes="tbl", border=0)

    cols = ["model", "seeds", "IC", "RMSE", "R2", "ICIR", "QLIKE", "MAE", "ic_days"]
    html = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><title>VN30 Panel Volatility Benchmark</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;max-width:1180px;margin:24px auto;padding:0 16px;color:#1f2937;background:#fafafa}}
h1,h2{{color:#111827}} .meta{{background:#fff;border:1px solid #e5e7eb;padding:12px 16px;border-radius:8px;margin-bottom:20px}}
.warn{{background:#fffbeb;border-left:4px solid #f59e0b;padding:10px 14px;margin:12px 0}}
table.tbl{{width:100%;border-collapse:collapse;background:#fff;font-size:13px;margin:12px 0 24px}}
table.tbl th,table.tbl td{{padding:6px 10px;border-bottom:1px solid #e5e7eb;text-align:right}}
table.tbl th:first-child,table.tbl td:first-child{{text-align:left;font-weight:600}}
table.tbl th{{background:#f3f4f6;position:sticky;top:0}}
table.tbl tr:hover{{background:#f9fafb}}
</style></head><body>
<h1>Kết quả thực nghiệm cổ phiếu thành phần VN30 (Biến động 5 phiên)</h1>
<div class="meta">
  <b>Mẫu kiểm tra toàn kỳ:</b> {meta['n_windows']} cửa sổ cuốn 504/63 phiên ({meta['test_start']} → {meta['test_end']}),
  {meta['total_test_rows']:,} cặp mã–ngày, {meta['total_test_days']:,} ngày kiểm tra ({meta['total_ic_eligible_days']:,} ngày có ≥ 20 mã hợp lệ để tính IC).
  <div class="warn"><b>Giới hạn rổ cố định:</b> Sử dụng 30 mã thành phần VN30 tại mốc 15/11/2026 (survivorship bias). Mọi ranh giới train/val/test/gate đều đã loại sạch nhãn chồng chéo và VIX Mỹ luôn trễ nghiêm ngặt (vix_date &lt; vn_date).</div>
</div>
<h2>1. Toàn kỳ (37 cửa sổ · 2017–2026 · trung bình 3 seed)</h2>
{df_to_html(all_tbl[cols], ["IC","RMSE","R2","ICIR","QLIKE","MAE"])}
<h2>2. Giai đoạn đủ ≥ 20 mã mỗi ngày (34 cửa sổ · 2018–2026)</h2>
{df_to_html(ic20_tbl[cols], ["IC","RMSE","R2","ICIR","QLIKE","MAE"])}
<h2>3. Giai đoạn xác nhận gần đây (2024–2026)</h2>
{df_to_html(conf_tbl[cols], ["IC","RMSE","R2","ICIR","QLIKE","MAE"])}
<h2>4. Kiểm định ghép cặp (Newey–West trễ 4, hai phía, hiệu chỉnh Bonferroni)</h2>
{df_to_html(tests, ["delta","se","tstat","p","bonferroni"])}
</body></html>"""
    (DEST / "comparison.html").write_text(html, encoding="utf-8")


def main():
    panel = pd.read_parquet(OUT / "panel.parquet", columns=["Date", "ticker", TARGET])
    eg5 = np.load(OUT / "eg5.npy")
    panel["EGARCH"] = eg5
    wins = pd.read_csv(DEST / "windows_schedule.csv")
    meta = json.loads((DEST / "data_summary.json").read_text(encoding="utf-8"))

    check_dates = {pd.Timestamp(wins.loc[i, "cut"]) for i in (3, 18, len(wins) - 1)}
    daily_frames = []

    for seed in SEEDS:
        seed_frames = []
        for _, w in wins.iterrows():
            j = int(w["block"])
            cut = pd.Timestamp(w["cut"])
            next_cut = pd.Timestamp(w["next_cut"])
            base_df = panel[(panel["Date"] >= cut) & (panel["Date"] < next_cut)].reset_index(drop=True)
            keys = ["Date", "ticker", TARGET]

            lin = pd.read_parquet(OUT / f"linear_{j:02d}.parquet")
            rg = pd.read_parquet(OUT / f"rg_{seed}_{j:02d}.parquet")
            tr = pd.read_parquet(OUT / f"trees_{seed}_{j:02d}.parquet")
            nt = pd.read_parquet(OUT / f"nets_{seed}_{j:02d}.parquet")
            gt = pd.read_parquet(OUT / f"gate_{seed}_{j:02d}.parquet")

            for name, f in [("lin", lin), ("rg", rg), ("tr", tr), ("nt", nt), ("gt", gt)]:
                assert f[keys].equals(base_df[keys]), f"Key mismatch in {name} seed={seed} block={j}"

            merged = base_df[keys].copy()
            if seed == 0:
                merged["EGARCH"] = base_df["EGARCH"].values
                for c in ["Persistence", "HAR", "Ridge", "Ridge_state"]:
                    merged[c] = lin[c].values
                for c in ["EWMA", "EWMA22", "Implied"]:
                    merged[c] = tr[c].values

            merged["RG-ResMoE"] = rg["RG-ResMoE"].values
            merged["MLP-S"] = rg["MLP-S"].values
            for c in ["ExtraTrees", "RF", "HistGB", "ExtraTrees_noVIX", "RF_noVIX", "HistGB_noVIX"]:
                merged[c] = tr[c].values
            for c in ["GRU", "MoE_2522", "GRU_noVIX", "MoE_noVIX"]:
                merged[c] = nt[c].values
            if seed == 0:
                for c in ["EGARCH_Informer", "EGARCH_Informer_noVIX"]:
                    merged[c] = nt[c].values
            for c in ["Equal", "Intercept", "Gate3", "Gate4", "Equal3_noVIX", "Intercept3_noVIX", "Gate3_noVIX"]:
                merged[c] = gt[c].values

            seed_frames.append(compute_block_daily(merged, j, check_dates if seed == 0 else set()))
        df_seed = pd.concat(seed_frames, ignore_index=True).assign(seed=seed)
        daily_frames.append(df_seed)

    daily = pd.concat(daily_frames, ignore_index=True)
    daily["year"] = daily["Date"].dt.year
    daily.to_parquet(OUT / "daily_scores_all.parquet", index=False)

    scopes = [
        ("all", daily),
        ("ic20_blocks", daily[daily["block"] >= 3]),
        ("without2020", daily[daily["year"] != 2020]),
        ("2018_2023", daily[(daily["year"] >= 2018) & (daily["year"] <= 2023)]),
        ("2024_2026", daily[daily["year"] >= 2024]),
    ]

    per_seed_rows = []
    for sname, sub in scopes:
        for seed, g in sub.groupby("seed"):
            per_seed_rows.append(summarize(g).reset_index().assign(scope=sname, seed=seed))
    per_seed = pd.concat(per_seed_rows, ignore_index=True)
    # Verify every model-seed in 'all' covers exact full test set
    all_ps = per_seed[per_seed["scope"] == "all"]
    assert all_ps["n"].eq(meta["total_test_rows"]).all(), "Incomplete row count in per_seed!"
    assert all_ps["days"].eq(meta["total_test_days"]).all(), "Incomplete day count in per_seed!"
    assert all_ps["ic_days"].eq(meta["total_ic_eligible_days"]).all(), "Incomplete ic_days in per_seed!"
    per_seed.to_csv(DEST / "per_seed.csv", index=False)

    metric_cols = ["IC", "RMSE", "MAE", "R2", "ICIR", "QLIKE"]
    agg = per_seed.groupby(["scope", "model"])[metric_cols + ["n", "days", "ic_days"]].mean()
    agg["seeds"] = per_seed.groupby(["scope", "model"]).size()
    agg.to_csv(DEST / "scores_mean.csv")

    # Yearly breakdown (mean across seeds)
    yr_rows = []
    for (yr, seed), g in daily.groupby(["year", "seed"]):
        yr_rows.append(summarize(g).reset_index().assign(year=yr, seed=seed))
    yearly = pd.concat(yr_rows, ignore_index=True).groupby(["year", "model"])[metric_cols + ["n", "days", "ic_days"]].mean()
    yearly.to_csv(DEST / "yearly.csv")

    # Per-window breakdown (mean across seeds)
    blk_rows = []
    for (blk, seed), g in daily.groupby(["block", "seed"]):
        blk_rows.append(summarize(g).reset_index().assign(block=blk, seed=seed))
    blocks = pd.concat(blk_rows, ignore_index=True).groupby(["block", "model"])[metric_cols + ["n", "days", "ic_days"]].mean()
    blocks.to_csv(DEST / "blocks.csv")

    # Paired statistical tests
    pairs_a = [
        ("Gate4", "RG-ResMoE"),
        ("Gate4", "Equal"),
        ("Gate4", "Intercept"),
        ("Gate4", "Gate3"),
        ("Gate4", "MoE_2522"),
        ("Gate4", "Gate3_noVIX"),
    ]
    pairs_b = [
        ("Gate3_noVIX", "RG-ResMoE"),
        ("Gate3_noVIX", "Equal3_noVIX"),
        ("Gate3_noVIX", "Intercept3_noVIX"),
    ]
    t1 = run_paired_suite(daily, "all", pairs_a, bonf_m=18)
    t2 = run_paired_suite(daily, "all_novix", pairs_b, bonf_m=9)
    t3 = run_paired_suite(daily[daily["block"] >= 3], "ic20_blocks", pairs_a, bonf_m=18)
    t4 = run_paired_suite(daily[daily["block"] >= 3], "ic20_novix", pairs_b, bonf_m=9)
    tests = pd.concat([t1, t2, t3, t4], ignore_index=True)
    tests.to_csv(DEST / "paired_tests.csv", index=False)

    write_html(agg, yearly, tests, meta)

    print("=== ALL 37 WINDOWS (2017-2026) — SORTED BY RMSE ===")
    print(agg.loc["all"].sort_values("RMSE")[["seeds", "IC", "RMSE", "R2", "ICIR", "QLIKE", "MAE"]].round(4).to_string())
    print("\n=== 2018-2026 (>=20 STOCKS EVERY DAY, 34 WINDOWS) — TOP 15 BY RMSE ===")
    print(agg.loc["ic20_blocks"].sort_values("RMSE").head(15)[["seeds", "IC", "RMSE", "R2", "ICIR", "QLIKE"]].round(4).to_string())
    print("\n=== 2024-2026 CONFIRMATION PERIOD — TOP 15 BY RMSE ===")
    print(agg.loc["2024_2026"].sort_values("RMSE").head(15)[["seeds", "IC", "RMSE", "R2", "ICIR", "QLIKE"]].round(4).to_string())
    print("\n=== PAIRED TESTS (ALL) ===")
    print(tests[tests["scope"].isin(["all", "all_novix"])][["scope", "metric", "lhs", "rhs", "delta", "p", "bonferroni", "n_days"]].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
