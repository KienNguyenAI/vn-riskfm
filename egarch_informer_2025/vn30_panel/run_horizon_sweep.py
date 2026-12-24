"""Multi-horizon volatility forecasting sweep on VN30 constituent stocks: H = 21 (1 month) and H = 63 (1 quarter).

Compares core models (Persistence, HAR, EGARCH, Ridge, MLP-S, RG-ResMoE, EWMA, ExtraTrees, GRU,
Implied, Equal, Intercept, Gate3, Gate4, plus VIX-free Equal3_noVIX, Intercept3_noVIX, Gate3_noVIX)
across 3 seeds with strict anti-leakage at every train/val/test/gate boundary (label_end < boundary).
"""
from pathlib import Path
import copy
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
from arch import arch_model
from scipy.stats import norm, spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DEST = Path(__file__).resolve().parent / "results" / "horizons"
DEST.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "data" / "rg_resmoe" / "src"))
sys.path.insert(0, str(ROOT / "egarch_informer_2025" / "benchmark"))
sys.path.insert(0, str(ROOT / "egarch_informer_2025" / "experts"))

import train_rg_resmoe as rg
from walk_forward import FEATURES
from learn import model as make_model
from gate import fit_gate, softmax

GATE_AUX = rg.GATE_AUX_FEATURES
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = True

SEEDS = [0, 1, 2]
MIN_IC_STOCKS = 20
DEV_DAYS = 504
STEP_DAYS = 63
SEQ_LEN = 22
BETA_WINDOW = 120
N_LAGS = 10


def rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_horizon_panel(H: int):
    target = f"target_fwd_vol_{H}"
    stocks = pd.read_csv(RAW / "vn30_stocks_ohlcv.csv", parse_dates=["date"])
    idx = pd.read_csv(RAW / "vn30_index.csv", parse_dates=["date"]).sort_values("date")
    vix_s = pd.read_csv(RAW / "vix.csv", parse_dates=["date"]).sort_values("date").set_index("date")["adj_close"].dropna()

    cal = pd.DatetimeIndex(sorted(idx["date"].unique()))
    cal_pos = pd.Series(np.arange(len(cal)), index=cal)
    vix_idx = vix_s.index.searchsorted(cal, side="left") - 1
    vix_dates = vix_s.index[vix_idx]
    assert (vix_dates < cal).all()
    vix_on_cal = pd.Series(vix_s.values[vix_idx], index=cal)

    frames = []
    aligned_returns = {}
    for code, g in stocks.sort_values(["code", "date"]).groupby("code", sort=True):
        g = g[g["date"].isin(cal)].set_index("date").sort_index()
        span = cal[(cal >= g.index.min()) & (cal <= g.index.max())]
        a = g.reindex(span)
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
        df["seq22_ok"] = log_ret.notna().rolling(SEQ_LEN).sum() == SEQ_LEN
        # Strict forward H-session realized volatility on consecutive VN calendar days t+1..t+H
        df[target] = log_ret.shift(-1).rolling(H).std(ddof=1).shift(-(H - 1)) * np.sqrt(252)
        pos = cal_pos.loc[span].values
        end_pos = pos + H
        df["label_end"] = np.where(end_pos < len(cal), cal.values[np.minimum(end_pos, len(cal) - 1)], np.datetime64("NaT"))
        df["vix"] = vix_on_cal.loc[span].values
        frames.append(df.reset_index())

    full = pd.concat(frames, ignore_index=True)
    mkt_ret = full.groupby("Date")["log_ret"].mean().rename("market_ret").sort_index()
    mkt_vol_20 = (mkt_ret.rolling(20, min_periods=5).std(ddof=1) * np.sqrt(252)).rename("market_vol_20")
    full = full.merge(mkt_ret, on="Date", how="left").merge(mkt_vol_20, on="Date", how="left")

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

    req = FEATURES + ["beta", "idio_vol_20", "market_vol_20", target, "label_end", "vix"]
    panel = panel[panel["seq22_ok"] & panel[req].notna().all(axis=1)].drop(columns=["seq22_ok"])
    panel = panel.sort_values(["Date", "ticker"]).reset_index(drop=True)
    assert (panel["label_end"] > panel["Date"]).all()

    # Build 22-day sequence x: [log_ret, |log_ret|, vix]
    x = np.empty((len(panel), SEQ_LEN, 3), dtype=np.float32)
    for code, g in panel.groupby("ticker", sort=False):
        r_s = aligned_returns[code]
        v_s = vix_on_cal.loc[r_s.index]
        idx_arr = r_s.index.get_indexer(g["Date"])
        seq_idx = idx_arr[:, None] + np.arange(-(SEQ_LEN - 1), 1)
        ret_seq = r_s.values[seq_idx]
        vix_seq = v_s.values[seq_idx]
        x[g.index.values] = np.stack([ret_seq, np.abs(ret_seq), vix_seq], axis=2)
    assert np.isfinite(x).all()

    # Rolling windows: keep 504 dev / 63 test; use 404/100 split for H=63 so val has >=37 clean days after label_end filter
    train_days = 404 if H >= 63 else 428
    dates = np.sort(panel["Date"].unique())
    cuts = dates[DEV_DAYS::STEP_DAYS]
    wins = []
    for j, (cut, end) in enumerate(zip(cuts, cuts[1:])):
        start = dates[j * STEP_DAYS]
        val_start = dates[j * STEP_DAYS + train_days]
        wins.append((j, pd.Timestamp(start), pd.Timestamp(val_start), pd.Timestamp(cut), pd.Timestamp(end)))

    # Causal EGARCH(1,1,1) multi-step forecast for horizon H
    eg_cut = wins[0][2]
    params = {}
    for code, r_s in aligned_returns.items():
        r = 100.0 * r_s
        fit = r.loc[r.index < eg_cut].dropna()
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
    eg_h = np.empty(len(panel), dtype=np.float64)
    for code, g in panel.groupby("ticker", sort=False):
        r = 100.0 * aligned_returns[code]
        w, a, gamma, b = params.get(code, fallback)
        idx_arr = r.index.get_indexer(g["Date"])
        h = w / (1.0 - b)
        v = np.empty(len(r), dtype=np.float64)
        for i, z in enumerate(r.values):
            if np.isfinite(z):
                u = z * np.exp(-0.5 * h)
                h = min(6.0, max(-5.0, w + b * h + a * (abs(u) - np.sqrt(2.0 / np.pi)) + gamma * u))
            v[i] = h
        path = v[idx_arr]
        total = np.exp(path)
        for _ in range(H - 1):
            path = w + b * path
            total = total + np.exp(path)
        eg_h[g.index.values] = np.sqrt(total / H * 252.0) / 100.0
    panel["EGARCH"] = eg_h

    # Analytical EWMA & Implied & state variables
    iv = pd.Series((x[:, -1, 2] / 100.0) ** 2)
    q = panel["log_ret"] ** 2 * 252.0
    smooth = lambda s, n: s.groupby(panel["ticker"]).transform(lambda v: v.rolling(n, min_periods=1).mean())
    panel["Implied"] = np.sqrt(iv * smooth(q, 252) / smooth(iv, 252)).clip(lower=1e-4)
    panel["stress"] = np.log(iv / smooth(iv, 126))
    panel["EWMA"] = np.sqrt(q.groupby(panel["ticker"]).transform(lambda v: v.ewm(alpha=0.06, adjust=False).mean())).clip(lower=1e-4)
    r_seq = x[:, :, 0]
    avg = (r_seq * r_seq).mean(1) + 1e-10
    panel["fast"] = np.log(((r_seq[:, -5:] ** 2).mean(1) + 1e-10) / avg)
    panel["down"] = np.arcsinh(np.maximum(-r_seq[:, -1], 0.0) / np.sqrt(avg))

    return panel, x, wins, target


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


def fit_gru_fast(x_t, y_t, tr_i, va_i, te_i, seed: int):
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
    with torch.no_grad():
        pred = net((x_t[te_i] - mu) / sd).cpu().numpy() * scale.item()
    assert np.isfinite(pred).all() and pred.min() > 0
    return pred


def score_daily(df: pd.DataFrame, target: str, block_id: int) -> pd.DataFrame:
    names = [c for c in df.columns if c not in ("Date", "ticker", target)]
    t = df["Date"]
    y = df[target]
    day_n = df.groupby(t)["ticker"].count()
    r = df[[target] + names].groupby(t).rank()
    c = r - r.groupby(t).transform("mean")
    ss = c.pow(2).groupby(t).sum()
    xy = c[names].mul(c[target], axis=0).groupby(t).sum()
    ic = xy.div(ss[names].mul(ss[target], axis=0).pow(0.5).replace(0, np.nan))
    ic.loc[day_n < MIN_IC_STOCKS, :] = np.nan

    frames = []
    for k in names:
        v = df[k]
        ratio = (y.clip(lower=1e-4) / v.clip(lower=1e-4)) ** 2
        b = pd.DataFrame(dict(
            n=1, sy=y, sy2=y * y, sse=(y - v) ** 2, sae=(y - v).abs(), sq=ratio - np.log(ratio) - 1.0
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
        ic_m = float(ic_s.mean()) if len(ic_s) else np.nan
        ic_sd = float(ic_s.std(ddof=0)) if len(ic_s) else np.nan
        sse = float(g["sse"].sum())
        sy, sy2 = float(g["sy"].sum()), float(g["sy2"].sum())
        rows.append(dict(
            model=k, n=n, days=int(len(g)), ic_days=int(len(ic_s)),
            IC=ic_m, RMSE=float(np.sqrt(sse / n)), MAE=float(g["sae"].sum() / n),
            R2=float(1.0 - sse / (sy2 - sy * sy / n)),
            ICIR=ic_m / ic_sd if (np.isfinite(ic_sd) and ic_sd > 0) else np.nan,
            QLIKE=float(g["sq"].sum() / n),
        ))
    return pd.DataFrame(rows).set_index("model").sort_values("RMSE")


def nw_test(diff: np.ndarray, lag: int = 4):
    diff = diff[np.isfinite(diff)]
    n = len(diff)
    u = diff - diff.mean()
    var = (u @ u + 2.0 * sum((1.0 - i / (lag + 1)) * (u[i:] @ u[:-i]) for i in range(1, lag + 1))) / (n * n)
    se = np.sqrt(max(var, 1e-30))
    return float(diff.mean()), float(2.0 * norm.sf(abs(diff.mean() / se))), n


def run_horizon(H: int):
    t0 = time.time()
    print(f"\n================ HORIZON H = {H} SESSIONS ================", flush=True)
    panel, x_np, wins, target = build_horizon_panel(H)
    print(f"Panel rows={len(panel)}, windows={len(wins)}, test={wins[0][3].date()}->{wins[-1][4].date()}", flush=True)

    x_vix = torch.tensor(x_np, device=DEVICE, dtype=torch.float32)
    x_novix = x_vix.clone(); x_novix[:, :, 2] = 0.0
    y_t = torch.tensor(panel[target].values, device=DEVICE, dtype=torch.float32)

    all_daily = []
    for seed in SEEDS:
        ts = time.time()
        history = []
        seed_daily = []
        for j, start, val_start, cut, next_cut in wins:
            tr_full = (panel["Date"] >= start) & (panel["label_end"] < cut)
            tr_mask = (panel["Date"] >= start) & (panel["label_end"] < val_start)
            va_mask = (panel["Date"] >= val_start) & (panel["label_end"] < cut)
            te_mask = (panel["Date"] >= cut) & (panel["Date"] < next_cut)

            tr_df = panel[tr_mask]
            va_df = panel[va_mask]
            te_df = panel[te_mask].reset_index(drop=True)
            assert tr_df["label_end"].max() < val_start and va_df["label_end"].max() < cut

            out = te_df[["Date", "ticker", target]].copy()

            # Deterministic baselines (once at seed 0)
            if seed == 0:
                tf_df = panel[tr_full]
                out["Persistence"] = te_df["vol_60" if H >= 63 else "vol_20"].values
                out["EGARCH"] = te_df["EGARCH"].values
                out["EWMA"] = te_df["EWMA"].values
                out["Implied"] = te_df["Implied"].values
                for name, cols in [("HAR", FEATURES[:3]), ("Ridge", FEATURES)]:
                    Xtr, Xte = tf_df[cols].to_numpy(), te_df[cols].to_numpy()
                    if name != "HAR":
                        sc = StandardScaler().fit(Xtr)
                        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
                    pred_l = Ridge(alpha=1.0).fit(Xtr, tf_df[target].values).predict(Xte)
                    out[name] = np.clip(pred_l, 0.0, None) if name == "HAR" else pred_l

            # RG-ResMoE + MLP-S
            sc_f = StandardScaler().fit(tr_df[FEATURES])
            tr_X, va_X, te_X = sc_f.transform(tr_df[FEATURES]), sc_f.transform(va_df[FEATURES]), sc_f.transform(te_df[FEATURES])
            sc_g = StandardScaler().fit(tr_df[GATE_AUX])
            tr_G = np.concatenate([tr_X, sc_g.transform(tr_df[GATE_AUX])], axis=1)
            va_G = np.concatenate([va_X, sc_g.transform(va_df[GATE_AUX])], axis=1)
            te_G = np.concatenate([te_X, sc_g.transform(te_df[GATE_AUX])], axis=1)

            f_glob = rg.train_global(tr_X, tr_df[target].values, va_X, va_df[target].values, len(FEATURES), seed, rg.GLOBAL_HIDDEN, rg.GLOBAL_LR)
            for p in f_glob.parameters():
                p.requires_grad_(False)
            exps, gate_net, _, _ = rg.train_residual_datadriven(
                f_glob, tr_X, tr_df[target].values, tr_G, va_X, va_df[target].values, va_G, va_df["Date"].values,
                len(FEATURES), rg.N_EXPERTS_ABLATION, rg.FROZEN_ALPHA, seed, rg.RESIDUAL_LR, rg.HIDDEN
            )
            rg_pred, _, _ = rg.predict_residual_datadriven(f_glob, exps, gate_net, te_X, te_G)
            with torch.no_grad():
                mlp_s = f_glob(torch.tensor(te_X, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            out["RG-ResMoE"] = rg_pred
            out["MLP-S"] = mlp_s

            # ExtraTrees (with and without VIX) using all CPU cores
            tr_idx, va_idx, te_idx = np.flatnonzero(tr_mask), np.flatnonzero(va_mask), np.flatnonzero(te_mask)
            kw = dict(n_estimators=64, min_samples_leaf=16, max_features=0.7, random_state=29 + seed, n_jobs=-1)
            et_vix = np.maximum(1e-5, ExtraTreesRegressor(**kw).fit(tree_features(x_np, tr_idx, True), tr_df[target].values).predict(tree_features(x_np, te_idx, True)))
            et_novix = np.maximum(1e-5, ExtraTreesRegressor(**kw).fit(tree_features(x_np, tr_idx, False), tr_df[target].values).predict(tree_features(x_np, te_idx, False)))
            out["ExtraTrees"] = et_vix
            out["ExtraTrees_noVIX"] = et_novix

            # GRU (with and without VIX)
            tr_i, va_i, te_i = torch.tensor(tr_idx, device=DEVICE), torch.tensor(va_idx, device=DEVICE), torch.tensor(te_idx, device=DEVICE)
            gru_vix = fit_gru_fast(x_vix, y_t, tr_i, va_i, te_i, seed)
            gru_novix = fit_gru_fast(x_novix, y_t, tr_i, va_i, te_i, seed)
            out["GRU"] = gru_vix
            out["GRU_noVIX"] = gru_novix

            # Build gate block dataframe
            z = te_df[["Date", "ticker", target, "label_end", "EWMA", "Implied", "fast", "down", "stress"]].copy()
            z["ExtraTrees"] = et_vix; z["ExtraTrees_noVIX"] = et_novix
            z["GRU"] = gru_vix; z["GRU_noVIX"] = gru_novix

            exp4 = ["EWMA", "ExtraTrees", "GRU", "Implied"]
            exp3_nv = ["EWMA", "ExtraTrees_noVIX", "GRU_noVIX"]
            out["Equal"] = np.sqrt((z[exp4].values ** 2).mean(axis=1))
            out["Equal3_noVIX"] = np.sqrt((z[exp3_nv].values ** 2).mean(axis=1))

            past = None
            if history:
                p_cat = pd.concat(history[-8:], ignore_index=True)
                p_cat = p_cat[p_cat["label_end"] < cut]
                if len(p_cat) >= 200:
                    assert p_cat["label_end"].max() < cut
                    past = p_cat

            for gname, cols, scols, int_only in [
                ("Gate4", exp4, ["fast", "down", "stress"], False),
                ("Intercept", exp4, ["fast", "down", "stress"], True),
                ("Gate3", exp4[:3], ["fast", "down", "stress"], False),
                ("Gate3_noVIX", exp3_nv, ["fast", "down"], False),
                ("Intercept3_noVIX", exp3_nv, ["fast", "down"], True),
            ]:
                def mk(df_):
                    f = np.maximum(df_[cols].values, 1e-4) ** 2
                    return np.column_stack([df_[scols].values, np.log(f).std(axis=1)]), f
                xv, fv = mk(z)
                if past is None:
                    out[gname] = np.sqrt(fv.mean(axis=1))
                else:
                    xt, ft = mk(past)
                    mu, sd = xt.mean(0), np.maximum(xt.std(0), 1e-6)
                    def des(a):
                        o = np.ones((len(a), 1))
                        return o if int_only else np.column_stack([o, np.clip((a - mu) / sd, -3.0, 3.0)])
                    beta = fit_gate(des(xt), ft, np.maximum(past[target].values, 1e-4) ** 2, loss_name="qlike")
                    w = softmax(des(xv) @ beta, axis=1)
                    out[gname] = np.sqrt((w * fv).sum(axis=1))

            history.append(z)
            if len(history) > 8:
                history.pop(0)

            seed_daily.append(score_daily(out, target, j))
        df_sd = pd.concat(seed_daily, ignore_index=True).assign(seed=seed)
        all_daily.append(df_sd)
        print(f"  H={H} seed={seed} finished in {time.time()-ts:.1f}s", flush=True)

    daily = pd.concat(all_daily, ignore_index=True)
    daily.to_parquet(DEST / f"daily_h{H}.parquet", index=False)

    ps = pd.concat([summarize(g).reset_index().assign(seed=sd) for sd, g in daily.groupby("seed")], ignore_index=True)
    ps.to_csv(DEST / f"per_seed_h{H}.csv", index=False)
    agg = ps.groupby("model")[["IC", "RMSE", "MAE", "R2", "ICIR", "QLIKE", "n", "days", "ic_days"]].mean()
    agg["seeds"] = ps.groupby("model").size()
    agg = agg.sort_values("RMSE")
    agg.to_csv(DEST / f"scores_h{H}.csv")

    # Paired tests
    trows = []
    for met, fn in [("IC", lambda d: d["IC"]), ("MSE", lambda d: d["sse"] / d["n"]), ("QLIKE", lambda d: d["sq"] / d["n"])]:
        piv = daily.assign(val=fn(daily)).pivot_table(index="Date", columns="model", values="val", aggfunc="mean")
        for lhs, rhs in [
            ("Equal", "RG-ResMoE"), ("Intercept", "RG-ResMoE"), ("Gate4", "RG-ResMoE"),
            ("Gate4", "Intercept"), ("Equal3_noVIX", "RG-ResMoE"), ("Intercept3_noVIX", "RG-ResMoE"),
        ]:
            d, p, nd = nw_test((piv[lhs] - piv[rhs]).values, lag=4)
            trows.append(dict(horizon=H, metric=met, lhs=lhs, rhs=rhs, delta=d, p=p, bonf18=min(1.0, 18 * p), n_days=nd))
    pd.DataFrame(trows).to_csv(DEST / f"tests_h{H}.csv", index=False)

    print(f"\n=== H={H} SUMMARY (total {time.time()-t0:.1f}s) ===", flush=True)
    print(agg[["seeds", "IC", "RMSE", "R2", "ICIR", "QLIKE", "ic_days"]].round(4).to_string(), flush=True)


def main():
    horizons = [int(h) for h in sys.argv[1:]] if len(sys.argv) > 1 else [21, 63]
    for H in horizons:
        run_horizon(H)


if __name__ == "__main__":
    main()
