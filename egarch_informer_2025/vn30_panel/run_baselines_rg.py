"""Step 3: Run classical baselines (Persistence, HAR, Ridge, Ridge_state) and RG-ResMoE + MLP-S (3 seeds) on VN30."""
from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "vn30_panel_runs"
DEST = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(ROOT / "data" / "rg_resmoe" / "src"))

import train_rg_resmoe as rg
from walk_forward import FEATURES, TARGET

GATE_AUX = rg.GATE_AUX_FEATURES  # ["market_vol_20", "idio_vol_20"]


def run_linear(panel: pd.DataFrame, wins: pd.DataFrame):
    print(f"Running classical baselines on {len(wins)} windows...", flush=True)
    for _, w in wins.iterrows():
        j = int(w["block"])
        path = OUT / f"linear_{j:02d}.parquet"
        if path.exists():
            continue
        start = pd.Timestamp(w["start"])
        cut = pd.Timestamp(w["cut"])
        next_cut = pd.Timestamp(w["next_cut"])

        tr = panel[(panel["Date"] >= start) & (panel["label_end"] < cut)]
        te = panel[(panel["Date"] >= cut) & (panel["Date"] < next_cut)]
        assert len(tr) == int(w["n_train_full"]) and len(te) == int(w["n_test"])
        assert tr["label_end"].max() < cut

        p = te[["Date", "ticker", TARGET]].copy().reset_index(drop=True)
        p["Persistence"] = te["vol_20"].values
        for name, cols in [("HAR", FEATURES[:3]), ("Ridge", FEATURES), ("Ridge_state", FEATURES + GATE_AUX)]:
            x = tr[cols].to_numpy()
            z = te[cols].to_numpy()
            if name != "HAR":
                scaler = StandardScaler().fit(x)
                x, z = scaler.transform(x), scaler.transform(z)
            vals = Ridge(alpha=1.0).fit(x, tr[TARGET].values).predict(z)
            p[name] = np.clip(vals, 0.0, None) if name == "HAR" else vals
        p.to_parquet(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
    print("Classical baselines done.", flush=True)


def run_rg_seed(panel: pd.DataFrame, wins: pd.DataFrame, seed: int):
    t0 = time.time()
    print(f"Running RG-ResMoE + MLP-S seed={seed} on device={rg.DEVICE}...", flush=True)
    for _, w in wins.iterrows():
        j = int(w["block"])
        path = OUT / f"rg_{seed}_{j:02d}.parquet"
        if path.exists():
            continue
        start = pd.Timestamp(w["start"])
        val_start = pd.Timestamp(w["val_start"])
        cut = pd.Timestamp(w["cut"])
        next_cut = pd.Timestamp(w["next_cut"])

        tr_df = panel[(panel["Date"] >= start) & (panel["label_end"] < val_start)]
        va_df = panel[(panel["Date"] >= val_start) & (panel["label_end"] < cut)]
        te_df = panel[(panel["Date"] >= cut) & (panel["Date"] < next_cut)]
        assert len(tr_df) == int(w["n_train"]) and len(va_df) == int(w["n_val"]) and len(te_df) == int(w["n_test"])
        assert tr_df["label_end"].max() < val_start and va_df["label_end"].max() < cut

        scaler = StandardScaler().fit(tr_df[FEATURES])
        train_X = scaler.transform(tr_df[FEATURES])
        val_X = scaler.transform(va_df[FEATURES])
        test_X = scaler.transform(te_df[FEATURES])
        train_y = tr_df[TARGET].values
        val_y = va_df[TARGET].values
        val_dates = va_df["Date"].values

        gate_scaler = StandardScaler().fit(tr_df[GATE_AUX])
        train_gate_X = np.concatenate([train_X, gate_scaler.transform(tr_df[GATE_AUX])], axis=1)
        val_gate_X = np.concatenate([val_X, gate_scaler.transform(va_df[GATE_AUX])], axis=1)
        test_gate_X = np.concatenate([test_X, gate_scaler.transform(te_df[GATE_AUX])], axis=1)

        f_global = rg.train_global(train_X, train_y, val_X, val_y, len(FEATURES), seed, rg.GLOBAL_HIDDEN, rg.GLOBAL_LR)
        for p in f_global.parameters():
            p.requires_grad_(False)

        experts, gate, best_val, best_val_ic = rg.train_residual_datadriven(
            f_global, train_X, train_y, train_gate_X, val_X, val_y, val_gate_X, val_dates,
            len(FEATURES), rg.N_EXPERTS_ABLATION, rg.FROZEN_ALPHA, seed, rg.RESIDUAL_LR, rg.HIDDEN
        )
        pred, dominant, gate_w = rg.predict_residual_datadriven(f_global, experts, gate, test_X, test_gate_X)
        with torch.no_grad():
            mlp_s = f_global(torch.tensor(test_X, dtype=torch.float32, device=rg.DEVICE)).cpu().numpy()

        rec = te_df[["Date", "ticker", TARGET]].copy().reset_index(drop=True)
        rec["RG-ResMoE"] = pred
        rec["MLP-S"] = mlp_s
        rec["dominant_expert"] = dominant
        for k in range(gate_w.shape[1]):
            rec[f"gate_w{k}"] = gate_w[:, k]
        assert np.isfinite(rec[["RG-ResMoE", "MLP-S"]].values).all()
        rec.to_parquet(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        if j % 10 == 0 or j == len(wins) - 1:
            print(f"  RG seed={seed} block={j:02d} n_te={len(rec)} elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    panel = pd.read_parquet(OUT / "panel.parquet")
    wins = pd.read_csv(DEST / "windows_schedule.csv")
    run_linear(panel, wins)
    seeds = [int(s) for s in sys.argv[1:]] if len(sys.argv) > 1 else [0, 1, 2]
    for s in seeds:
        run_rg_seed(panel, wins, s)


if __name__ == "__main__":
    main()
