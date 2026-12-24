"""Run the 6 selected models (HAR, EGARCH, RG-ResMoE, Equal, Intercept, Gate4) across 6 VN30 historical milestones (M1..M6).

Strict anti-leakage at every Train/Val and Val/Test cut (label_end < boundary):
  M1: Train 2015-04..2018-12 | Val 2019 | Test 2020         (Pre-COVID -> COVID shock)
  M2: Train 2015-04..2020-12 | Val 2021 | Test 2022         (Calm + COVID -> 2022 bear market)
  M3: Train 2020-01..2022-12 | Val 2023 | Test 2024         (From COVID -> 2024 recovery)
  M4: Train 2020-01..2023-12 | Val 2024 | Test 2025-2026    (From COVID -> latest 2025-2026)
  M5: Train 2015-04..2023-12 | Val 2024 | Test 2025-2026    (Full 2015 -> latest 2025-2026)
  M6: Train 2021-01..2023-12 | Val 2024 | Test 2025-2026    (Post-COVID 2021 -> latest 2025-2026)
"""
from pathlib import Path
import copy
import sys
import time
import numpy as np
import pandas as pd
import torch
from arch import arch_model
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "data" / "vn30_panel_runs"
DEST = Path(__file__).resolve().parent / "results" / "milestones"
DEST.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "data" / "rg_resmoe" / "src"))
sys.path.insert(0, str(ROOT / "egarch_informer_2025" / "benchmark"))
sys.path.insert(0, str(ROOT / "egarch_informer_2025" / "experts"))

import train_rg_resmoe as rg
from walk_forward import FEATURES
from learn import model as make_model
from gate import fit_gate, softmax

TARGET = "target_fwd_vol_5"
GATE_AUX = rg.GATE_AUX_FEATURES
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True

SEEDS = [0, 1, 2]
MIN_IC_STOCKS = 20
EXP4 = ["EWMA", "ExtraTrees", "GRU", "Implied"]
MODELS6 = ["HAR", "EGARCH", "RG-ResMoE", "Equal", "Intercept", "Gate4"]

MILESTONES = [
    ("M1", "Tiền COVID -> 2020",     "2015-04-07", "2019-01-01", "2020-01-01", "2021-01-01"),
    ("M2", "2015-2020 -> 2022",      "2015-04-07", "2021-01-01", "2022-01-01", "2023-01-01"),
    ("M3", "Từ COVID -> 2024",       "2020-01-01", "2023-01-01", "2024-01-01", "2025-01-01"),
    ("M4", "Từ COVID -> 2025-2026",  "2020-01-01", "2024-01-01", "2025-01-01", "2027-01-01"),
    ("M5", "Từ 2015 -> 2025-2026",   "2015-04-07", "2024-01-01", "2025-01-01", "2027-01-01"),
    ("M6", "Hậu COVID -> 2025-2026", "2021-01-01", "2024-01-01", "2025-01-01", "2027-01-01"),
]


def tree_features(x_arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    r = x_arr[idx, :, 0]
    v = x_arr[idx, :, 2]
    cols = [r[:, -1], np.abs(r[:, -1]), v[:, -1], v[:, -1] - v[:, -2]]
    for k in (2, 5, 10, 22):
        z = r[:, -k:]
        cols.extend([z.sum(1), z.std(1), (np.minimum(z, 0.0) ** 2).mean(1), np.abs(z).max(1)])
    return np.stack(cols, axis=1)


def fit_gru_fast(x_t, y_t, tr_i, va_i, eval_indices, seed: int):
    torch.manual_seed(seed)
    net = make_model("GRU").to(DEVICE)
    opt = torch.optim.Adam(net.parameters(), lr=0.004, fused=(DEVICE.type == "cuda"))
    mu = x_t[tr_i, -1].mean(0)
    sd = x_t[tr_i, -1].std(0, unbiased=False).clamp_min(1e-8)
    scale = y_t[tr_i].mean()

    tx = (x_t[tr_i] - mu) / sd
    ty = y_t[tr_i] / scale
    vx = (x_t[va_i] - mu) / sd
    vy = y_t[va_i] / scale

    gen = torch.Generator(device=DEVICE).manual_seed(seed * 1009 + 7)
    best, best_state, best_ep = float("inf"), None, 0
    for ep in range(1, 121):
        net.train()
        perm = torch.randperm(len(tx), device=DEVICE, generator=gen)
        for batch in perm.split(1024):
            opt.zero_grad(set_to_none=True)
            loss = (net(tx[batch]) - ty[batch]).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        if ep % 2 == 0:
            net.eval()
            with torch.no_grad():
                err = (net(vx) - vy).square().mean().item()
            if err < best:
                best, best_ep, best_state = err, ep, copy.deepcopy(net.state_dict())
            elif ep - best_ep >= 16:
                break
    net.load_state_dict(best_state)
    net.eval()
    preds = []
    with torch.no_grad():
        for idx_t in eval_indices:
            p = net((x_t[idx_t] - mu) / sd).cpu().numpy() * scale.item()
            assert np.isfinite(p).all() and p.min() > 0
            preds.append(p)
    return preds


def fit_causal_egarch(panel: pd.DataFrame, ret_df: pd.DataFrame, tr_start: pd.Timestamp, val_start: pd.Timestamp):
    params = {}
    for code in sorted(ret_df.columns):
        r = 100.0 * ret_df[code]
        fit = r.loc[(r.index >= tr_start) & (r.index < val_start)].dropna()
        if len(fit) < 180:
            continue
        try:
            m = arch_model(fit, mean="Zero", vol="EGARCH", p=1, o=1, q=1, rescale=False).fit(disp="off", show_warning=False)
            w, a, gamma, b = m.params.values
            if m.convergence_flag == 0 and 0.0 <= b < 0.999 and a >= 0.0 and abs(w / (1.0 - b)) < 6.0:
                params[code] = m.params.values
        except (ValueError, ArithmeticError):
            pass
    fallback = np.median(list(params.values()), axis=0)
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
        path = v[idx]
        total = np.exp(path)
        for _ in range(4):
            path = w + b * path
            total = total + np.exp(path)
        eg5[g.index.values] = np.sqrt(total / 5.0 * 252.0) / 100.0
    return eg5


def score_df(df: pd.DataFrame) -> pd.DataFrame:
    names = [c for c in df.columns if c not in ("Date", "ticker", TARGET)]
    t = df["Date"]
    y = df[TARGET]
    day_n = df.groupby(t)["ticker"].count()
    r = df[[TARGET] + names].groupby(t).rank()
    c = r - r.groupby(t).transform("mean")
    ss = c.pow(2).groupby(t).sum()
    xy = c[names].mul(c[TARGET], axis=0).groupby(t).sum()
    ic = xy.div(ss[names].mul(ss[TARGET], axis=0).pow(0.5).replace(0, np.nan))
    ic.loc[day_n < MIN_IC_STOCKS, :] = np.nan

    rows = []
    for k in names:
        v = df[k]
        ratio = (y.clip(lower=1e-4) / v.clip(lower=1e-4)) ** 2
        sse = float(((y - v) ** 2).sum())
        n = len(y)
        sy, sy2 = float(y.sum()), float((y * y).sum())
        ic_s = ic[k].dropna()
        ic_m = float(ic_s.mean())
        ic_sd = float(ic_s.std(ddof=0))
        rows.append(dict(
            model=k, n=n, days=int(day_n.shape[0]), ic_days=int(len(ic_s)),
            IC=ic_m, RMSE=float(np.sqrt(sse / n)),
            R2=float(1.0 - sse / (sy2 - sy * sy / n)),
            ICIR=ic_m / ic_sd if ic_sd > 0 else np.nan,
            QLIKE=float((ratio - np.log(ratio) - 1.0).mean()),
        ))
    return pd.DataFrame(rows)


def main():
    t_all = time.time()
    panel = pd.read_parquet(RUN / "panel.parquet")
    ret_df = pd.read_parquet(RUN / "aligned_returns.parquet")
    x_np = np.load(RUN / "x.npy")

    iv = pd.Series((x_np[:, -1, 2] / 100.0) ** 2)
    q = panel["log_ret"] ** 2 * 252.0
    smooth = lambda s, n: s.groupby(panel["ticker"]).transform(lambda v: v.rolling(n, min_periods=1).mean())
    panel["Implied"] = np.sqrt(iv * smooth(q, 252) / smooth(iv, 252)).clip(lower=1e-4)
    panel["stress"] = np.log(iv / smooth(iv, 126))
    panel["EWMA"] = np.sqrt(q.groupby(panel["ticker"]).transform(lambda v: v.ewm(alpha=0.06, adjust=False).mean())).clip(lower=1e-4)
    r_seq = x_np[:, :, 0]
    avg = (r_seq * r_seq).mean(1) + 1e-10
    panel["fast"] = np.log(((r_seq[:, -5:] ** 2).mean(1) + 1e-10) / avg)
    panel["down"] = np.arcsinh(np.maximum(-r_seq[:, -1], 0.0) / np.sqrt(avg))

    x_vix = torch.tensor(x_np, device=DEVICE, dtype=torch.float32)
    y_t = torch.tensor(panel[TARGET].values, device=DEVICE, dtype=torch.float32)

    all_rows = []
    meta_rows = []

    for mid, label, s_tr, s_va, s_te, s_end in MILESTONES:
        tm = time.time()
        tr_start, val_start, cut, end = map(pd.Timestamp, (s_tr, s_va, s_te, s_end))
        tr_full_mask = (panel["Date"] >= tr_start) & (panel["label_end"] < cut)
        tr_mask = (panel["Date"] >= tr_start) & (panel["label_end"] < val_start)
        va_mask = (panel["Date"] >= val_start) & (panel["label_end"] < cut)
        te_mask = (panel["Date"] >= cut) & (panel["Date"] < end)

        tr_df = panel[tr_mask]
        va_df = panel[va_mask].reset_index(drop=True)
        te_df = panel[te_mask].reset_index(drop=True)
        assert tr_df["label_end"].max() < val_start and va_df["label_end"].max() < cut

        meta_rows.append(dict(
            milestone=mid, label=label,
            train=f"{tr_df['Date'].min().date()}..{tr_df['Date'].max().date()}",
            val=f"{va_df['Date'].min().date()}..{va_df['Date'].max().date()}",
            test=f"{te_df['Date'].min().date()}..{te_df['Date'].max().date()}",
            n_train=len(tr_df), n_val=len(va_df), n_test=len(te_df),
            test_days=int(te_df["Date"].nunique()),
        ))

        eg5_np = fit_causal_egarch(panel, ret_df, tr_start, val_start)
        tr_idx, va_idx, te_idx = np.flatnonzero(tr_mask), np.flatnonzero(va_mask), np.flatnonzero(te_mask)
        tr_i, va_i, te_i = torch.tensor(tr_idx, device=DEVICE), torch.tensor(va_idx, device=DEVICE), torch.tensor(te_idx, device=DEVICE)

        for seed in SEEDS:
            out = te_df[["Date", "ticker", TARGET]].copy()

            if seed == 0:
                tf_df = panel[tr_full_mask]
                out["EGARCH"] = eg5_np[te_idx]
                pv = Ridge(alpha=1.0).fit(tf_df[FEATURES[:3]].to_numpy(), tf_df[TARGET].values).predict(te_df[FEATURES[:3]].to_numpy())
                out["HAR"] = np.clip(pv, 0.0, None)

            # RG-ResMoE
            sc_f = StandardScaler().fit(tr_df[FEATURES])
            tr_X, va_X, te_X = sc_f.transform(tr_df[FEATURES]), sc_f.transform(va_df[FEATURES]), sc_f.transform(te_df[FEATURES])
            sc_g = StandardScaler().fit(tr_df[GATE_AUX])
            tr_G = np.concatenate([tr_X, sc_g.transform(tr_df[GATE_AUX])], axis=1)
            va_G = np.concatenate([va_X, sc_g.transform(va_df[GATE_AUX])], axis=1)
            te_G = np.concatenate([te_X, sc_g.transform(te_df[GATE_AUX])], axis=1)

            f_glob = rg.train_global(tr_X, tr_df[TARGET].values, va_X, va_df[TARGET].values, len(FEATURES), seed, rg.GLOBAL_HIDDEN, rg.GLOBAL_LR)
            for p in f_glob.parameters():
                p.requires_grad_(False)
            exps, gate_net, _, _ = rg.train_residual_datadriven(
                f_glob, tr_X, tr_df[TARGET].values, tr_G, va_X, va_df[TARGET].values, va_G, va_df["Date"].values,
                len(FEATURES), rg.N_EXPERTS_ABLATION, rg.FROZEN_ALPHA, seed, rg.RESIDUAL_LR, rg.HIDDEN
            )
            rg_pred, _, _ = rg.predict_residual_datadriven(f_glob, exps, gate_net, te_X, te_G)
            out["RG-ResMoE"] = rg_pred

            # ExtraTrees & GRU (with VIX)
            kw = dict(n_estimators=64, min_samples_leaf=16, max_features=0.7, random_state=29 + seed, n_jobs=-1)
            et_m = ExtraTreesRegressor(**kw).fit(tree_features(x_np, tr_idx), tr_df[TARGET].values)
            gru_te, gru_va = fit_gru_fast(x_vix, y_t, tr_i, va_i, [te_i, va_i], seed)

            z = te_df[["Date", "ticker", TARGET, "label_end", "EWMA", "Implied", "fast", "down", "stress"]].copy()
            z["ExtraTrees"] = np.maximum(1e-5, et_m.predict(tree_features(x_np, te_idx)))
            z["GRU"] = gru_te

            zv = va_df[["Date", "ticker", TARGET, "label_end", "EWMA", "Implied", "fast", "down", "stress"]].copy()
            zv["ExtraTrees"] = np.maximum(1e-5, et_m.predict(tree_features(x_np, va_idx)))
            zv["GRU"] = gru_va
            assert zv["label_end"].max() < cut

            out["Equal"] = np.sqrt((z[EXP4].values ** 2).mean(axis=1))

            for gname, int_only in [("Intercept", True), ("Gate4", False)]:
                def mk(df_):
                    f = np.maximum(df_[EXP4].values, 1e-4) ** 2
                    return np.column_stack([df_[["fast", "down", "stress"]].values, np.log(f).std(axis=1)]), f
                xt, ft = mk(zv)
                xv, fv = mk(z)
                mu, sd = xt.mean(0), np.maximum(xt.std(0), 1e-6)
                def des(a):
                    o = np.ones((len(a), 1))
                    return o if int_only else np.column_stack([o, np.clip((a - mu) / sd, -3.0, 3.0)])
                beta = fit_gate(des(xt), ft, np.maximum(zv[TARGET].values, 1e-4) ** 2, loss_name="qlike")
                w = softmax(des(xv) @ beta, axis=1)
                out[gname] = np.sqrt((w * fv).sum(axis=1))

            all_rows.append(score_df(out).assign(milestone=mid, label=label, seed=seed))

        print(f"Milestone {mid} ({label}) done in {time.time()-tm:.1f}s", flush=True)

    per_seed = pd.concat(all_rows, ignore_index=True)
    per_seed.to_csv(DEST / "milestones_per_seed.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(DEST / "milestones_meta.csv", index=False)

    agg = per_seed.groupby(["milestone", "label", "model"])[["IC", "RMSE", "R2", "ICIR", "QLIKE"]].mean().reset_index()
    agg["seeds"] = per_seed.groupby(["milestone", "label", "model"]).size().values
    agg.to_csv(DEST / "milestones_summary.csv", index=False)

    mids = [m[0] for m in MILESTONES]
    print(f"\n=== ALL 6 MILESTONES FINISHED IN {time.time()-t_all:.1f}s ===")
    for met in ("IC", "RMSE", "R2", "QLIKE"):
        print(f"\n--- {met} ---")
        piv = agg.pivot(index="model", columns="milestone", values=met).loc[MODELS6, mids]
        print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
