#!/usr/bin/env python3
"""
transfer_plotter.py — Compare individual (single-environment) training against
transfer / continual runs, and quantify transfer.

Inputs
------
--individual  CSV of single-environment runs:
                  iteration, env_id, seed, experiment_seed, mean_return
--transfer    CSV of continual / curriculum runs (the one with orderings):
                  iteration, environment, seed, experiment_seed, order, mean_return [, metrics...]
              (`env_id` is accepted in place of `environment` in either file.)

Figures / outputs
-----------------
reward_vs_individual_env{N}.png
    For each environment, the seed-averaged reward curve of the individual
    baseline overlaid with every transfer ordering, aligned on "steps since
    entering this environment" so they are directly comparable.

transfer_ratio.png
    Per environment, the transfer ratio for each ordering:
        (transfer_sum - individual_sum) / individual_sum
    where *_sum is the reward total normalized by iteration count (Sigma reward
    / #iterations; identical to the raw-total ratio when the per-env iteration
    counts match, which they do when individual and each phase run for
    `level_switch` iterations). Positive = the environment did better inside the
    curriculum than trained alone (positive transfer); negative = negative
    transfer. Numbers are also printed and written to transfer_ratio.csv.

Aggregation
-----------
Curves and sums are means over repetitions (AGGREGATE_OVER = seed +
experiment_seed) with a shaded band / error bars.

Usage
-----
    python transfer_plotter.py --individual ind.csv --transfer transfer.csv
    python transfer_plotter.py --individual ind.csv --transfer transfer.csv --outdir plots --band sem
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================================
# Config
# ============================================================================
AGGREGATE_OVER = ["seed", "experiment_seed"]
BAND = "std"            # "std" | "sem" | "ci95"
BAND_ALPHA = 0.18
INDIVIDUAL_COLOR = "0.25"   # dark grey, kept distinct from the ordering colours

plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 11, "legend.fontsize": 9})

ORDER_COLORS = {}       # filled in main()


# ============================================================================
# Helpers
# ============================================================================
def load(path):
    df = pd.read_csv(path).rename(columns={"env_id": "environment"})
    if "order" in df.columns:
        df["order"] = df["order"].astype(str)
    return df

def present(df, cols): return [c for c in cols if c in df.columns]

def add_phase_step(df, extra):
    """0,1,2,... within each environment's run/segment, aligned across reps."""
    df = df.sort_values("iteration").copy()
    keys = present(df, ["environment"] + extra + AGGREGATE_OVER)
    df["phase_step"] = df.groupby(keys, sort=False).cumcount()
    return df

def aggregate(df, value_col, group_cols, x_col):
    g = df.groupby(group_cols + [x_col])[value_col]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["std"] = out["std"].fillna(0.0)
    sem = out["std"] / np.sqrt(out["count"].clip(lower=1))
    out["band"] = {"std": out["std"], "sem": sem, "ci95": 1.96 * sem}[BAND]
    return out

def band_plot(ax, sub, x, color, label=None, style="-"):
    sub = sub.sort_values(x)
    ax.plot(sub[x], sub["mean"], style, color=color, label=label)
    ax.fill_between(sub[x], sub["mean"] - sub["band"], sub["mean"] + sub["band"],
                    color=color, alpha=BAND_ALPHA)

def norm_sum(s): return s.sum() / len(s)


# ============================================================================
# Plot 1: per-environment reward — individual baseline vs transfer orderings
# ============================================================================
def plot_reward_vs_individual(ind, trans, outdir):
    saved = []
    ind_p = add_phase_step(ind, [])
    trans_p = add_phase_step(trans, ["order"])
    ind_agg = aggregate(ind_p, "mean_return", ["environment"], "phase_step")
    trans_agg = aggregate(trans_p, "mean_return", ["environment", "order"], "phase_step")

    for env in sorted(trans["environment"].unique()):
        fig, ax = plt.subplots(figsize=(8, 5))
        base = ind_agg[ind_agg.environment == env]
        if len(base):
            band_plot(ax, base, "phase_step", INDIVIDUAL_COLOR,
                      label="individual", style="--")
        for order, od in trans_agg[trans_agg.environment == env].groupby("order"):
            band_plot(ax, od, "phase_step", ORDER_COLORS[order], label=f"transfer {order}")
        ax.set_title(f"Environment {env} — individual vs. transfer")
        ax.set_xlabel("iteration within this environment's phase")
        ax.set_ylabel("mean return")
        ax.legend()
        fig.tight_layout()
        p = outdir / f"reward_vs_individual_env{env}.png"
        fig.savefig(p, dpi=150); plt.close(fig); saved.append(p)
    return saved


# ============================================================================
# Plot 2 + table: transfer ratio
# ============================================================================
def transfer_ratio(ind, trans, outdir):
    irk = present(ind, ["environment"] + AGGREGATE_OVER)
    trk = present(trans, ["order", "environment"] + AGGREGATE_OVER)

    # individual normalized sum per env (mean over reps = the baseline)
    ind_rep = ind.groupby(irk)["mean_return"].agg(norm_sum).rename("v").reset_index()
    ind_base = ind_rep.groupby("environment")["v"].mean()        # baseline per env

    # transfer normalized sum per rep, then ratio against the env baseline
    trans_rep = trans.groupby(trk)["mean_return"].agg(norm_sum).rename("v").reset_index()
    trans_rep["base"] = trans_rep["environment"].map(ind_base)
    trans_rep["ratio"] = (trans_rep["v"] - trans_rep["base"]) / trans_rep["base"]

    ratio = (trans_rep.groupby(["environment", "order"])["ratio"]
             .agg(["mean", "std"]).reset_index())
    # also keep the absolute sums for the table
    trans_sum = trans_rep.groupby(["environment", "order"])["v"].mean().rename("transfer_sum")

    orders = sorted(trans["order"].unique())
    envs = sorted(trans["environment"].unique())
    width = 0.8 / max(len(orders), 1)
    x = np.arange(len(envs))

    fig, ax = plt.subplots(figsize=(8, 5))
    for j, order in enumerate(orders):
        sub = ratio[ratio.order == order].set_index("environment").reindex(envs)
        off = (j - (len(orders) - 1) / 2) * width
        b = ax.bar(x + off, sub["mean"] * 100, width, yerr=sub["std"].fillna(0) * 100,
                   capsize=3, color=ORDER_COLORS[order], label=f"transfer {order}")
        ax.bar_label(b, fmt="%.1f%%", padding=2, fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels([f"env {e}" for e in envs])
    ax.set_xlabel("environment"); ax.set_ylabel("transfer ratio  (%)")
    ax.set_title("Transfer ratio: (transfer − individual) / individual")
    ax.legend()
    fig.tight_layout()
    p = outdir / "transfer_ratio.png"; fig.savefig(p, dpi=150); plt.close(fig)

    # table -> console + CSV
    tbl = ratio.merge(trans_sum, on=["environment", "order"])
    tbl["individual_sum"] = tbl["environment"].map(ind_base)
    tbl = tbl.rename(columns={"mean": "ratio", "std": "ratio_std"})[
        ["environment", "order", "individual_sum", "transfer_sum", "ratio", "ratio_std"]
    ].sort_values(["environment", "order"])
    tbl.to_csv(outdir / "transfer_ratio.csv", index=False)

    print("  transfer ratio (Sigma reward / #it; ratio = (transfer - individual)/individual):")
    for env in envs:
        print(f"    env {env}  (individual baseline = {ind_base[env]:.2f})")
        for order in orders:
            r = tbl[(tbl.environment == env) & (tbl.order == order)]
            if len(r):
                row = r.iloc[0]
                print(f"        {order:>6}: transfer={row['transfer_sum']:7.2f}  "
                      f"ratio={row['ratio']*100:+6.1f}% +/- {row['ratio_std']*100:4.1f}%")
    print(f"  -> {outdir / 'transfer_ratio.csv'}")
    return p


# ============================================================================
# Main
# ============================================================================
def main():
    global BAND, ORDER_COLORS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--individual", default="ind.csv")
    ap.add_argument("--transfer", default="transfer.csv")
    ap.add_argument("--outdir", default="plots")
    ap.add_argument("--band", default=BAND, choices=["std", "sem", "ci95"])
    args = ap.parse_args()
    BAND = args.band

    ind = load(args.individual)
    trans = load(args.transfer)
    if "order" not in trans.columns:
        raise SystemExit("The --transfer CSV needs an 'order' column.")
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    orders = sorted(trans["order"].unique())
    cmap = plt.get_cmap("tab10")
    ORDER_COLORS = {o: cmap(i % 10) for i, o in enumerate(orders)}

    print(f"individual: {len(ind)} rows · {ind['environment'].nunique()} env(s) · "
          f"{ind['seed'].nunique()} seed(s)")
    print(f"transfer:   {len(trans)} rows · {trans['environment'].nunique()} env(s) · "
          f"{len(orders)} ordering(s) · {trans['seed'].nunique()} seed(s)")

    print("Reward — individual vs transfer:")
    for p in plot_reward_vs_individual(ind, trans, outdir):
        print(f"  -> {p}")
    print("Transfer ratio:")
    print(f"  -> {transfer_ratio(ind, trans, outdir)}")
    print("Done.")


if __name__ == "__main__":
    main()