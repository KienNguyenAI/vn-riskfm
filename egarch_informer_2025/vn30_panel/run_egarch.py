"""Fit causal EGARCH(1,1,1) per ticker using returns strictly before Block 0 val_start."""
from pathlib import Path
import numpy as np
import pandas as pd
from arch import arch_model

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "vn30_panel_runs"
DEST = Path(__file__).resolve().parent / "results"


def main():
    panel = pd.read_parquet(OUT / "panel.parquet", columns=["Date", "ticker"])
    wins = pd.read_csv(DEST / "windows_schedule.csv")
    ret_df = pd.read_parquet(OUT / "aligned_returns.parquet")

    # Strictly before val_start of window 0 (no lookahead into val or test)
    cut = pd.Timestamp(wins["val_start"].iloc[0])
    params = {}
    for code in sorted(ret_df.columns):
        r = 100.0 * ret_df[code]
        fit = r.loc[r.index < cut].dropna()
        if len(fit) < 180:
            continue
        try:
            m = arch_model(fit, mean="Zero", vol="EGARCH", p=1, o=1, q=1, rescale=False).fit(
                disp="off", show_warning=False
            )
            w, a, gamma, b = m.params.values
            if m.convergence_flag == 0 and 0.0 <= b < 0.999 and a >= 0.0 and abs(w / (1.0 - b)) < 6.0:
                params[code] = m.params.values
        except (ValueError, ArithmeticError):
            pass

    fallback = np.median(list(params.values()), axis=0)
    print(f"EGARCH fitted for {len(params)}/{ret_df.shape[1]} tickers before {cut.date()}; fallback={fallback.round(5)}", flush=True)

    eg1 = np.empty((len(panel), 22), dtype=np.float32)
    eg5 = np.empty(len(panel), dtype=np.float64)
    for code, g in panel.groupby("ticker", sort=False):
        r = 100.0 * ret_df[code]
        w, a, gamma, b = params.get(code, fallback)
        idx = r.index.get_indexer(g["Date"])
        h = w / (1.0 - b)
        v = np.empty(len(r), dtype=np.float64)
        for i, z in enumerate(r.values):
            if np.isfinite(z):
                u = z * np.exp(-0.5 * h)
                h = min(6.0, max(-5.0, w + b * h + a * (abs(u) - np.sqrt(2.0 / np.pi)) + gamma * u))
            v[i] = h
        eg1[g.index.values] = np.exp(v[idx[:, None] + np.arange(-21, 1)])
        path = v[idx]
        total = np.exp(path)
        for _ in range(4):
            path = w + b * path
            total = total + np.exp(path)
        eg5[g.index.values] = np.sqrt(total / 5.0 * 252.0) / 100.0

    assert np.isfinite(eg1).all() and np.isfinite(eg5).all()
    pd.DataFrame.from_dict(params, orient="index", columns=["omega", "alpha", "gamma", "beta"]).to_csv(
        DEST / "eg_params.csv", index_label="ticker"
    )
    np.save(OUT / "eg1.npy", eg1)
    np.save(OUT / "eg5.npy", eg5)
    print("Saved eg1.npy and eg5.npy", eg1.shape, eg5.shape, flush=True)


if __name__ == "__main__":
    main()
