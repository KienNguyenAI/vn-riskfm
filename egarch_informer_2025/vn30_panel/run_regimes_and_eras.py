"""Analyze VN30 H=5 panel results across 4 causal market volatility regimes and 5 historical eras."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data" / "vn30_panel_runs"
RES = Path(__file__).resolve().parent / "results"
OUT_DIR = RES / "horizons"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CORE15 = [
    "Persistence", "EGARCH", "HAR", "Ridge",
    "EGARCH_Informer", "MLP-S", "RG-ResMoE",
    "MoE_2522", "Gate3", "Equal", "Intercept", "Gate4",
    "Equal3_noVIX", "Intercept3_noVIX", "Gate3_noVIX",
]


def summarize(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for k, g in daily.groupby("model"):
        n = int(g["n"].sum())
        ic_s = g["IC"].dropna()
        ic_m = float(ic_s.mean()) if len(ic_s) else np.nan
        ic_sd = float(ic_s.std(ddof=0)) if len(ic_s) else np.nan
        sse = float(g["sse"].sum())
        sy, sy2 = float(g["sy"].sum()), float(g["sy2"].sum())
        rows.append(dict(
            model=k, n=n, days=int(len(g)), ic_days=int(len(ic_s)),
            IC=ic_m, RMSE=float(np.sqrt(sse / n)),
            R2=float(1.0 - sse / (sy2 - sy * sy / n)),
            ICIR=ic_m / ic_sd if (np.isfinite(ic_sd) and ic_sd > 0) else np.nan,
            QLIKE=float(g["sq"].sum() / n),
        ))
    return pd.DataFrame(rows).set_index("model")


def main():
    panel = pd.read_parquet(RUN / "panel.parquet", columns=["Date", "market_vol_20", "label_end"])
    mkt = panel.groupby("Date")["market_vol_20"].first().sort_index()
    wins = pd.read_csv(RES / "windows_schedule.csv", parse_dates=["start", "cut", "next_cut"])
    daily = pd.read_parquet(RUN / "daily_scores_all.parquet")
    daily = daily[daily["model"].isin(CORE15)].copy()

    # Strictly causal regime assignment per test date using P25/P75/P90 of training market_vol_20
    regime_map = {}
    for _, w in wins.iterrows():
        tr_dates = mkt.loc[(mkt.index >= w["start"]) & (mkt.index < w["cut"])]
        p25, p75, p90 = np.percentile(tr_dates.values, [25, 75, 90])
        te_dates = mkt.loc[(mkt.index >= w["cut"]) & (mkt.index < w["next_cut"])]
        for dt, val in te_dates.items():
            if val < p25:
                reg = "Low"
            elif val < p75:
                reg = "Normal"
            elif val < p90:
                reg = "High"
            else:
                reg = "Extreme"
            regime_map[dt] = reg

    daily["regime"] = daily["Date"].map(regime_map)
    assert daily["regime"].notna().all()

    # 5 historical eras of VN30
    def era_of(yr):
        if yr <= 2019:
            return "2017-2019"
        if yr == 2020:
            return "2020_COVID"
        if yr <= 2022:
            return "2021-2022"
        if yr <= 2024:
            return "2023-2024"
        return "2025-2026"

    daily["era"] = daily["Date"].dt.year.map(era_of)

    # Aggregate across seeds per regime
    reg_rows = []
    for (reg, sd), g in daily.groupby(["regime", "seed"]):
        reg_rows.append(summarize(g).reset_index().assign(regime=reg, seed=sd))
    reg_df = pd.concat(reg_rows, ignore_index=True).groupby(["regime", "model"])[["IC", "RMSE", "R2", "ICIR", "QLIKE", "days", "ic_days"]].mean()
    reg_df.to_csv(OUT_DIR / "vn30_regimes_h5.csv")

    # Aggregate across seeds per era
    era_rows = []
    for (era, sd), g in daily.groupby(["era", "seed"]):
        era_rows.append(summarize(g).reset_index().assign(era=era, seed=sd))
    era_df = pd.concat(era_rows, ignore_index=True).groupby(["era", "model"])[["IC", "RMSE", "R2", "ICIR", "QLIKE", "days", "ic_days"]].mean()
    era_df.to_csv(OUT_DIR / "vn30_eras_h5.csv")

    key7 = ["RG-ResMoE", "Equal", "Intercept", "Gate4", "Equal3_noVIX", "Intercept3_noVIX", "Gate3_noVIX"]
    print("=== VN30 H=5 BY MARKET REGIME (RMSE & QLIKE & IC) ===")
    for met in ("IC", "RMSE", "QLIKE"):
        print(f"\n--- {met} ---")
        piv = reg_df.reset_index().pivot(index="model", columns="regime", values=met).loc[key7, ["Low", "Normal", "High", "Extreme"]]
        print(piv.round(4).to_string())

    print("\n=== VN30 H=5 BY HISTORICAL ERA (IC & RMSE & QLIKE) ===")
    eras = ["2017-2019", "2020_COVID", "2021-2022", "2023-2024", "2025-2026"]
    for met in ("IC", "RMSE", "QLIKE"):
        print(f"\n--- {met} ---")
        piv = era_df.reset_index().pivot(index="model", columns="era", values=met).loc[key7, eras]
        print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
