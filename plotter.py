#!/usr/bin/env python3

import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


AGGREGATE_OVER = ["seed", "experiment_seed"]   # collapsed into the band
BAND = "std"                                    # "std" | "sem" | "ci95"
REWARD_XAXIS = "phase"                          # per-env plot x: "phase" | "global"
SHOW_TASK_BOUNDARIES = True
BAND_ALPHA = 0.18

plt.rcParams.update({
    "axes.grid": True, "grid.alpha": 0.3, "font.size": 11, "legend.fontsize": 9,
})

METRIC_PAIRS = [
    ("Hessian rank",          "value_hessian_rank",          "policy_hessian_rank"),
    ("Dormant-neuron ratio",  "dormant_neurons_ratio_value", "dormant_neurons_ratio_policy"),
    ("Effective rank",        "effective_rank_value",        "effective_rank_policy"),
]

ORDER_COLORS = {} 

def slug(s): return re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower()

def _present(df, cols): return [c for c in cols if c in df.columns]

def rep_keys(df, extra):
    return _present(df, extra + AGGREGATE_OVER)

def aggregate(df, value_col, group_cols, x_col):
    """Mean + band of value_col over reps, keyed by group_cols + x_col."""
    g = df.groupby(group_cols + [x_col])[value_col]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["std"] = out["std"].fillna(0.0)
    sem = out["std"] / np.sqrt(out["count"].clip(lower=1))
    out["band"] = {"std": out["std"], "sem": sem, "ci95": 1.96 * sem}[BAND]
    return out

def task_boundaries(df):
    bounds = set()
    for _, g in df.sort_values("iteration").groupby(rep_keys(df, ["order"]), sort=False):
        envs, its = g["environment"].to_numpy(), g["iteration"].to_numpy()
        for i in range(1, len(envs)):
            if envs[i] != envs[i - 1]:
                bounds.add(its[i])
    return sorted(bounds)

def draw_boundaries(ax, bounds):
    for b in bounds:
        ax.axvline(b, color="gray", ls=":", alpha=0.6, lw=1)

def band_plot(ax, sub, x, color, style="-", label=None):
    sub = sub.sort_values(x)
    ax.plot(sub[x], sub["mean"], style, color=color, label=label)
    ax.fill_between(sub[x], sub["mean"] - sub["band"], sub["mean"] + sub["band"],
                    color=color, alpha=BAND_ALPHA)

def plot_rewards_per_env(df, outdir):
    saved = []
    if REWARD_XAXIS == "phase":
        d = df.sort_values("iteration").copy()
        d["phase_step"] = d.groupby(rep_keys(d, ["environment", "order"]), sort=False).cumcount()
        x_col, x_label = "phase_step", "iteration within this environment's phase"
    else:
        d, x_col, x_label = df, "iteration", "iteration"

    agg = aggregate(d, "mean_return", ["environment", "order"], x_col)
    for env, env_df in agg.groupby("environment"):
        fig, ax = plt.subplots(figsize=(8, 5))
        for order, od in env_df.groupby("order"):
            band_plot(ax, od, x_col, ORDER_COLORS[order], label=f"order {order}")
        ax.set_title(f"Environment {env} — mean return")
        ax.set_xlabel(x_label); ax.set_ylabel("mean return")
        ax.legend(title="ordering")
        fig.tight_layout()
        p = outdir / f"reward_env{env}.png"; fig.savefig(p, dpi=150); plt.close(fig)
        saved.append(p)
    return saved

def plot_full_training_reward(df, outdir):
    d = df.sort_values("iteration").copy()
    # per-rep running reward sum normalized by iteration count
    rk = rep_keys(d, ["order"])
    d["cum_reward_norm"] = (d.groupby(rk)["mean_return"].cumsum()
                            / (d.groupby(rk).cumcount() + 1))

    reward_agg = aggregate(d, "mean_return", ["order"], "iteration")
    cum_agg = aggregate(d, "cum_reward_norm", ["order"], "iteration")
    bounds = task_boundaries(df)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    for order, od in reward_agg.groupby("order"):
        band_plot(ax1, od, "iteration", ORDER_COLORS[order], label=f"order {order}")
    draw_boundaries(ax1, bounds)
    ax1.set_ylabel("mean return"); ax1.set_title("Full training — mean return")
    ax1.legend(title="ordering")

    for order, od in cum_agg.groupby("order"):
        band_plot(ax2, od, "iteration", ORDER_COLORS[order], label=f"order {order}")
        od = od.sort_values("iteration"); xf, yf = od["iteration"].iloc[-1], od["mean"].iloc[-1]
        ax2.annotate(f"{yf:.1f}", (xf, yf), color=ORDER_COLORS[order],
                     fontsize=9, ha="right", va="bottom")
    draw_boundaries(ax2, bounds)
    ax2.set_xlabel("iteration")
    ax2.set_ylabel("Σ reward / #iterations")
    ax2.set_title("Running reward sum, normalized by iteration (final point = overall average)")
    ax2.legend(title="ordering")

    fig.tight_layout()
    p = outdir / "reward_full_training.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p

def plot_reward_sums(df, outdir):
    def norm_sum(s): return s.sum() / len(s)
    rk = rep_keys(df, ["order"])

    full = df.groupby(rk)["mean_return"].agg(norm_sum).rename("v").reset_index()
    full_agg = full.groupby("order")["v"].agg(["mean", "std"]).reset_index()

    perenv = df.groupby(rk + ["environment"])["mean_return"].agg(norm_sum).rename("v").reset_index()
    perenv_agg = perenv.groupby(["order", "environment"])["v"].agg(["mean", "std"]).reset_index()

    orders = sorted(df["order"].unique())
    envs = sorted(df["environment"].unique())
    groups = [(f"env {e}", e) for e in envs] + [("full training", "all")]
    width = 0.8 / max(len(orders), 1)
    x = np.arange(len(groups))

    def cell(order, key):
        r = (full_agg[full_agg.order == order] if key == "all"
             else perenv_agg[(perenv_agg.order == order) & (perenv_agg.environment == key)])
        if not len(r):
            return np.nan, 0.0
        return r["mean"].iloc[0], r["std"].fillna(0).iloc[0]

    fig, ax = plt.subplots(figsize=(8, 5))
    for j, order in enumerate(orders):
        heights = [cell(order, key)[0] for _, key in groups]
        errs = [cell(order, key)[1] for _, key in groups]
        off = (j - (len(orders) - 1) / 2) * width
        b = ax.bar(x + off, heights, width, yerr=errs, capsize=3,
                   color=ORDER_COLORS[order], label=f"order {order}")
        ax.bar_label(b, fmt="%.1f", padding=2, fontsize=8)

    ax.set_xticks(x); ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlabel("environment"); ax.set_ylabel("Σ reward / #iterations")
    ax.set_title("Normalized reward sum — each environment across orderings")
    ax.legend(title="ordering")
    fig.tight_layout()
    p = outdir / "reward_sums.png"; fig.savefig(p, dpi=150); plt.close(fig)

    # tidy table -> console + CSV
    perenv_tbl = perenv_agg.rename(columns={"mean": "norm_sum", "std": "norm_sum_std"})
    perenv_tbl["scope"] = "env " + perenv_tbl["environment"].astype(str)
    full_tbl = full_agg.rename(columns={"mean": "norm_sum", "std": "norm_sum_std"})
    full_tbl["environment"] = "all"; full_tbl["scope"] = "full training"
    table = pd.concat([perenv_tbl, full_tbl], ignore_index=True)[
        ["order", "environment", "scope", "norm_sum", "norm_sum_std"]
    ].sort_values(["environment", "order"])
    table.to_csv(outdir / "reward_sums.csv", index=False)

    print("  normalized reward sums (Sigma reward / #iterations, mean +/- std over reps):")
    for label, key in groups:
        print(f"    {label}:")
        for order in orders:
            m, s = cell(order, key)
            print(f"        order {order:>6}   {m:8.2f} +/- {s:5.2f}")
    print(f"  -> {outdir / 'reward_sums.csv'}")
    return p

def plot_metric_pair(df, title, value_col, policy_col, outdir):
    if not _present(df, [value_col, policy_col]):
        print(f"  ! skipping '{title}': columns not found"); return None
    bounds = task_boundaries(df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, col, net in [(axes[0], value_col, "value"), (axes[1], policy_col, "policy")]:
        if col not in df.columns:
            ax.set_visible(False); continue
        agg = aggregate(df, col, ["order"], "iteration")
        for order, od in agg.groupby("order"):
            band_plot(ax, od, "iteration", ORDER_COLORS[order], label=f"order {order}")
        draw_boundaries(ax, bounds)
        ax.set_title(f"{title} — {net} network")
        ax.set_xlabel("iteration"); ax.legend(title="ordering")
    axes[0].set_ylabel(title)
    fig.tight_layout()
    p = outdir / f"{slug(title)}.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p

def main():
    global BAND, REWARD_XAXIS, ORDER_COLORS
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", nargs="?", default="3_base.csv")
    p.add_argument("--outdir", default="plots/3_base")
    p.add_argument("--band", default=BAND, choices=["std", "sem", "ci95"])
    p.add_argument("--reward-xaxis", default=REWARD_XAXIS, choices=["phase", "global"])
    args = p.parse_args()
    BAND, REWARD_XAXIS = args.band, args.reward_xaxis

    df = pd.read_csv(args.csv)
    df["order"] = df["order"].astype(str)
    outdir = Path(args.outdir); outdir.mkdir(parents=True, exist_ok=True)

    orders = sorted(df["order"].unique())
    cmap = plt.get_cmap("tab10")
    ORDER_COLORS = {o: cmap(i % 10) for i, o in enumerate(orders)}

    print(f"Loaded {len(df)} rows · {df['environment'].nunique()} env(s) · "
          f"{len(orders)} ordering(s) · {df['seed'].nunique()} seed(s) · "
          f"{df['experiment_seed'].nunique()} experiment(s)")

    print("Reward — per environment:")
    for p_ in plot_rewards_per_env(df, outdir): print(f"  -> {p_}")
    print("Reward — full training:")
    print(f"  -> {plot_full_training_reward(df, outdir)}")
    print("Reward — normalized sums:")
    print(f"  -> {plot_reward_sums(df, outdir)}")
    print("Metrics (value | policy panels):")
    for title, v, pol in METRIC_PAIRS:
        r = plot_metric_pair(df, title, v, pol, outdir)
        if r: print(f"  -> {r}")
    print("Done.")

if __name__ == "__main__":
    main()