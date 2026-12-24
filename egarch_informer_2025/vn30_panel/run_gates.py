"""Step 4 & 5: Run Gate4, Gate3, Intercept, Equal (with VIX) and Gate3_noVIX, Intercept3_noVIX, Equal3_noVIX (VIX-free)."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "vn30_panel_runs"
DEST = Path(__file__).resolve().parent / "results"
sys.path.insert(0, str(ROOT / "egarch_informer_2025" / "experts"))

from gate import fit_gate, softmax

TARGET = "target_fwd_vol_5"
EXP4 = ["EWMA", "ExtraTrees", "GRU", "Implied"]
EXP3_NOVIX = ["EWMA", "ExtraTrees_noVIX", "GRU_noVIX"]


def run_seed(wins: pd.DataFrame, seed: int):
    history = []
    w4_log = []
    w3_novix_log = []

    for _, w in wins.iterrows():
        j = int(w["block"])
        cut = pd.Timestamp(w["cut"])
        z = pd.read_parquet(OUT / f"trees_{seed}_{j:02d}.parquet")
        g = pd.read_parquet(OUT / f"nets_{seed}_{j:02d}.parquet")
        keys = ["Date", "ticker", TARGET]
        assert z[keys].equals(g[keys])
        z["GRU"] = g["GRU"].values
        z["GRU_noVIX"] = g["GRU_noVIX"].values

        # Equal variance blends
        z["Equal"] = np.sqrt((z[EXP4].values ** 2).mean(axis=1))
        z["Equal3_noVIX"] = np.sqrt((z[EXP3_NOVIX].values ** 2).mean(axis=1))

        past = None
        if history:
            past = pd.concat(history[-8:], ignore_index=True)
            past = past[past["label_end"] < cut]
            assert len(past) > 0 and past["label_end"].max() < cut

        configs = [
            ("Gate4", EXP4, ["fast", "down", "stress"], False),
            ("Intercept", EXP4, ["fast", "down", "stress"], True),
            ("Gate3", EXP4[:3], ["fast", "down", "stress"], False),
            ("Gate3_noVIX", EXP3_NOVIX, ["fast", "down"], False),
            ("Intercept3_noVIX", EXP3_NOVIX, ["fast", "down"], True),
        ]

        for name, cols, state_cols, intercept_only in configs:
            def make_state(df):
                f = np.maximum(df[cols].values, 1e-4) ** 2
                spread = np.log(f).std(axis=1)
                return np.column_stack([df[state_cols].values, spread]), f

            xv, fv = make_state(z)
            if j == 0 or past is None:
                weights = np.full((len(z), len(cols)), 1.0 / len(cols))
                z[name] = np.sqrt((weights * fv).sum(axis=1))
                if name == "Gate4":
                    w4_log.append(dict(block=j, last_label="", n_past=0, **{c: 1.0 / len(cols) for c in cols}))
                elif name == "Gate3_noVIX":
                    w3_novix_log.append(dict(block=j, last_label="", n_past=0, **{c: 1.0 / len(cols) for c in cols}))
                continue

            xt, ft = make_state(past)
            mu = xt.mean(axis=0)
            sd = np.maximum(xt.std(axis=0), 1e-6)

            def design(arr):
                ones = np.ones((len(arr), 1))
                if intercept_only:
                    return ones
                return np.column_stack([ones, np.clip((arr - mu) / sd, -3.0, 3.0)])

            beta = fit_gate(design(xt), ft, np.maximum(past[TARGET].values, 1e-4) ** 2, loss_name="qlike")
            weights = softmax(design(xv) @ beta, axis=1)
            np.testing.assert_allclose(weights.sum(axis=1), 1.0, atol=1e-9)
            z[name] = np.sqrt((weights * fv).sum(axis=1))

            if name == "Gate4":
                w4_log.append(dict(
                    block=j, last_label=str(past["label_end"].max().date()), n_past=len(past),
                    **{c: float(weights[:, i].mean()) for i, c in enumerate(cols)}
                ))
            elif name == "Gate3_noVIX":
                w3_novix_log.append(dict(
                    block=j, last_label=str(past["label_end"].max().date()), n_past=len(past),
                    **{c: float(weights[:, i].mean()) for i, c in enumerate(cols)}
                ))

        history.append(z)
        if len(history) > 8:
            history.pop(0)

        keep = keys + [
            "Equal", "Intercept", "Gate4", "Gate3",
            "Equal3_noVIX", "Intercept3_noVIX", "Gate3_noVIX",
        ]
        assert np.isfinite(z[keep[3:]].values).all()
        p_out = OUT / f"gate_{seed}_{j:02d}.parquet"
        z[keep].to_parquet(p_out.with_suffix(".tmp"), index=False)
        p_out.with_suffix(".tmp").replace(p_out)

    pd.DataFrame(w4_log).to_csv(DEST / f"weights_gate4_{seed}.csv", index=False)
    pd.DataFrame(w3_novix_log).to_csv(DEST / f"weights_gate3_novix_{seed}.csv", index=False)
    print(f"Gate models seed={seed} done ({len(wins)} blocks).", flush=True)


def main():
    wins = pd.read_csv(DEST / "windows_schedule.csv")
    seeds = [int(s) for s in sys.argv[1:]] if len(sys.argv) > 1 else [0, 1, 2]
    for s in seeds:
        run_seed(wins, s)


if __name__ == "__main__":
    main()
