"""Step 4 & 5: Run analytical/tree experts and neural models (with VIX and without VIX) across 3 seeds on VN30."""
from pathlib import Path
import copy
import sys
import time
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "vn30_panel_runs"
DEST = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(ROOT / "egarch_informer_2025" / "benchmark"))

from learn import model as make_model

TARGET = "target_fwd_vol_5"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True
torch.set_num_threads(1)


def tree_features(x_arr: np.ndarray, idx: np.ndarray, use_vix: bool) -> np.ndarray:
    r = x_arr[idx, :, 0]
    cols = [r[:, -1], np.abs(r[:, -1])]
    if use_vix:
        v = x_arr[idx, :, 2]
        cols.extend([v[:, -1], v[:, -1] - v[:, -2]])
    for k in (2, 5, 10, 22):
        z = r[:, -k:]
        cols.extend([z.sum(1), z.std(1), (np.minimum(z, 0.0) ** 2).mean(1), np.abs(z).max(1)])
    return np.stack(cols, axis=1)


def run_trees(panel: pd.DataFrame, x: np.ndarray, wins: pd.DataFrame, seeds):
    # Precompute causal per-ticker EWMA, EWMA22, Implied (VIX), stress
    df = panel[["Date", "ticker", TARGET, "label_end", "log_ret"]].copy()
    iv = pd.Series((x[:, -1, 2] / 100.0) ** 2)
    q = df["log_ret"] ** 2 * 252.0

    def smooth(s, n):
        return s.groupby(df["ticker"]).transform(lambda v: v.rolling(n, min_periods=1).mean())

    df["Implied"] = np.sqrt(iv * smooth(q, 252) / smooth(iv, 252)).clip(lower=1e-4)
    df["stress"] = np.log(iv / smooth(iv, 126))
    df["EWMA"] = np.sqrt(
        q.groupby(df["ticker"]).transform(lambda v: v.ewm(alpha=0.06, adjust=False).mean())
    ).clip(lower=1e-4)
    w22 = 0.94 ** np.arange(21, -1, -1)
    df["EWMA22"] = np.clip(np.sqrt((x[:, :, 0] ** 2) @ (w22 / w22.sum()) * 252.0), 1e-4, None)

    for seed in seeds:
        t0 = time.time()
        print(f"Running trees + analytical experts seed={seed}...", flush=True)
        for _, w in wins.iterrows():
            j = int(w["block"])
            path = OUT / f"trees_{seed}_{j:02d}.parquet"
            if path.exists():
                continue
            start = pd.Timestamp(w["start"])
            val_start = pd.Timestamp(w["val_start"])
            cut = pd.Timestamp(w["cut"])
            next_cut = pd.Timestamp(w["next_cut"])

            tr_idx = np.flatnonzero((df["Date"] >= start) & (df["label_end"] < val_start))
            te_idx = np.flatnonzero((df["Date"] >= cut) & (df["Date"] < next_cut))
            assert len(tr_idx) == int(w["n_train"]) and len(te_idx) == int(w["n_test"])

            z = df.iloc[te_idx][["Date", "ticker", TARGET, "label_end", "EWMA", "EWMA22", "Implied", "stress"]].copy().reset_index(drop=True)
            r = x[te_idx, :, 0]
            avg = (r * r).mean(1) + 1e-10
            z["fast"] = np.log(((r[:, -5:] ** 2).mean(1) + 1e-10) / avg)
            z["down"] = np.arcsinh(np.maximum(-r[:, -1], 0.0) / np.sqrt(avg))

            y_tr = df[TARGET].values[tr_idx]
            rs = 29 + seed
            kw = dict(n_estimators=64, min_samples_leaf=16, max_features=0.7, random_state=rs, n_jobs=3)
            with threadpool_limits(limits=1):
                for use_vix, suffix in [(True, ""), (False, "_noVIX")]:
                    xt = tree_features(x, tr_idx, use_vix=use_vix)
                    xv = tree_features(x, te_idx, use_vix=use_vix)
                    for name, clf in [
                        ("ExtraTrees", ExtraTreesRegressor(**kw)),
                        ("RF", RandomForestRegressor(**kw)),
                        ("HistGB", HistGradientBoostingRegressor(
                            max_iter=80, max_leaf_nodes=7, learning_rate=0.04,
                            min_samples_leaf=30, l2_regularization=10.0,
                            early_stopping=False, random_state=rs
                        )),
                    ]:
                        z[name + suffix] = np.maximum(1e-5, clf.fit(xt, y_tr).predict(xv))

            z.to_parquet(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
        print(f"  Trees seed={seed} done in {time.time()-t0:.1f}s", flush=True)


def fit_net(kind: str, x_t: torch.Tensor, y_t: torch.Tensor, tr_i: torch.Tensor, va_i: torch.Tensor, te_i: torch.Tensor, seed: int):
    torch.manual_seed(seed)
    net = make_model(kind).to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=0.004, fused=(DEVICE.type == "cuda"))
    mu = x_t[tr_i, -1].mean(0)
    sd = x_t[tr_i, -1].std(0, unbiased=False).clamp_min(1e-8)
    scale = y_t[tr_i].mean()

    tx = (x_t[tr_i] - mu) / sd
    ty = y_t[tr_i] / scale
    vx = (x_t[va_i] - mu) / sd
    vy = y_t[va_i] / scale

    gen = torch.Generator(device=DEVICE).manual_seed(seed * 1009 + 7)
    best = float("inf")
    best_state = None
    best_epoch = 0
    batch_size = 256
    for epoch in range(1, 101):
        net.train()
        perm = torch.randperm(len(tx), device=DEVICE, generator=gen)
        for batch in perm.split(batch_size):
            opt.zero_grad(set_to_none=True)
            loss = (net(tx[batch]) - ty[batch]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        if epoch % 2 == 0:
            net.eval()
            with torch.no_grad():
                err = (net(vx) - vy).square().mean().item()
            if err < best:
                best = err
                best_epoch = epoch
                best_state = copy.deepcopy(net.state_dict())
            elif epoch - best_epoch >= 16:
                break

    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        pred = net((x_t[te_i] - mu) / sd).cpu().numpy() * scale.item()
    assert np.isfinite(pred).all() and pred.min() > 0
    return pred, best_epoch


def run_nets(panel: pd.DataFrame, x_np: np.ndarray, eg1_np: np.ndarray, wins: pd.DataFrame, seeds):
    x_vix = torch.tensor(x_np, device=DEVICE, dtype=torch.float32)
    x_novix = x_vix.clone()
    x_novix[:, :, 2] = 0.0

    xe_vix = x_vix.clone()
    xe_vix[:, :, 1] = torch.tensor(eg1_np, device=DEVICE, dtype=torch.float32)
    xe_novix = xe_vix.clone()
    xe_novix[:, :, 2] = 0.0

    y_t = torch.tensor(panel[TARGET].values, device=DEVICE, dtype=torch.float32)

    specs = [
        ("GRU", "GRU", x_vix),
        ("MoE_2522", "MoE", x_vix),
        ("EGARCH_Informer", "EGARCH_Informer", xe_vix),
        ("GRU_noVIX", "GRU", x_novix),
        ("MoE_noVIX", "MoE", x_novix),
        ("EGARCH_Informer_noVIX", "EGARCH_Informer", xe_novix),
    ]

    for seed in seeds:
        t0 = time.time()
        # Match us_panel protocol: EGARCH_Informer (supplementary benchmark) runs 1 seed (seed 0);
        # GRU & MoE (and their VIX-free variants) run all 3 seeds.
        seed_specs = specs if seed == 0 else [s for s in specs if not s[0].startswith("EGARCH_Informer")]
        print(f"Running {len(seed_specs)} neural configs seed={seed} on {DEVICE}...", flush=True)
        for _, w in wins.iterrows():
            j = int(w["block"])
            path = OUT / f"nets_{seed}_{j:02d}.parquet"
            if path.exists():
                continue
            start = pd.Timestamp(w["start"])
            val_start = pd.Timestamp(w["val_start"])
            cut = pd.Timestamp(w["cut"])
            next_cut = pd.Timestamp(w["next_cut"])

            tr_idx = np.flatnonzero((panel["Date"] >= start) & (panel["label_end"] < val_start))
            va_idx = np.flatnonzero((panel["Date"] >= val_start) & (panel["label_end"] < cut))
            te_idx = np.flatnonzero((panel["Date"] >= cut) & (panel["Date"] < next_cut))
            assert len(tr_idx) == int(w["n_train"]) and len(va_idx) == int(w["n_val"]) and len(te_idx) == int(w["n_test"])

            tr_i = torch.tensor(tr_idx, device=DEVICE)
            va_i = torch.tensor(va_idx, device=DEVICE)
            te_i = torch.tensor(te_idx, device=DEVICE)

            out_df = panel.iloc[te_idx][["Date", "ticker", TARGET]].copy().reset_index(drop=True)
            for col_name, kind, x_in in seed_specs:
                pred, ep = fit_net(kind, x_in, y_t, tr_i, va_i, te_i, seed)
                out_df[col_name] = pred
                out_df[col_name + "_ep"] = ep

            out_df.to_parquet(path.with_suffix(".tmp"), index=False)
            path.with_suffix(".tmp").replace(path)
            if j % 10 == 0 or j == len(wins) - 1:
                print(f"  Nets seed={seed} block={j:02d} elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    panel = pd.read_parquet(OUT / "panel.parquet")
    wins = pd.read_csv(DEST / "windows_schedule.csv")
    x = np.load(OUT / "x.npy")
    eg1 = np.load(OUT / "eg1.npy")
    seeds = [int(s) for s in sys.argv[1:]] if len(sys.argv) > 1 else [0, 1, 2]
    run_trees(panel, x, wins, seeds)
    run_nets(panel, x, eg1, wins, seeds)


if __name__ == "__main__":
    main()
