#!/usr/bin/env python3
"""
Compare cp / pc orderings against RANDOM orderings across many perturbation sets.

For each perturbation set (perturb_seed) it needs:
  - the continual aggregated results:  results/<exp_env{pseed}>_aggregated.csv
  - the cp/pc prediction:              results/<pert_spec>_s<seed>_td_<opt>_cppc.json

For each set it computes the within-set RANK (1 = best of the 6 orderings) of cp and
pc, by average reward and by retention. "Random" = the orderings that are neither cp
nor pc (its expected rank is the dashed reference line). Aggregates across all sets and
plots the distributions, so you can see whether cp (or pc) systematically beats random.

Usage:
  python compare_cp_pc.py --env_name CartPole-v1 --level_num 3 \
      --obs_perturb_range 2 --perturb_seeds 0-29 --expert_seed 0 --td_option option1
"""
import os
import glob
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

C_CP, C_PC, C_RND = "#3b6fb6", "#d1495b", "#9aa0a6"


def parse_seeds(spec):
    out = []
    for tok in spec.split(","):
        tok = tok.strip()
        if "-" in tok:
            a, b = tok.split("-"); out += list(range(int(a), int(b) + 1))
        elif tok:
            out.append(int(tok))
    return out


def within_set_rank(agg, metric, order_str):
    """rank of order_str among all orderings by `metric` (1 = highest)."""
    ranked = agg.sort_values(metric, ascending=False).reset_index(drop=True)
    pos = ranked.index[ranked["order"] == order_str]
    return int(pos[0]) + 1 if len(pos) else None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_name", default="CartPole-v1")
    ap.add_argument("--level_num", type=int, default=3)
    ap.add_argument("--level_switch", type=int, default=100)
    ap.add_argument("--obs_perturb_range", type=float, default=2)
    ap.add_argument("--opt", default="base")
    ap.add_argument("--perturb_seeds", default="0-29", help="e.g. 0-29 or 0,1,2")
    ap.add_argument("--expert_seed", type=int, default=0, help="seed used for the TD experts")
    ap.add_argument("--td_option", default="option1", choices=["option1", "option2"])
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()

    pseeds = parse_seeds(args.perturb_seeds)
    metrics = ["mean_episodic_return_mean", "retention_mean"]
    rows = []            # per-set records
    missing = []

    for ps in pseeds:
        exp = (f"{args.env_name}l{args.level_num}s{args.level_switch}"
               f"p{float(args.obs_perturb_range)}_dqn_{args.opt}_env{ps}")
        agg_path = f"{args.results_dir}/{exp}_aggregated.csv"
        pert_spec = f"{args.env_name}_n{args.level_num}_p{float(args.obs_perturb_range)}_ps{ps}"
        cppc_path = (f"{args.results_dir}/{pert_spec}_s{args.expert_seed}"
                     f"_td_{args.td_option}_cppc.json")
        if not (os.path.exists(agg_path) and os.path.exists(cppc_path)):
            missing.append(ps); continue

        agg = pd.read_csv(agg_path); agg["order"] = agg["order"].astype(str)
        cppc = json.load(open(cppc_path))
        n_ord = len(agg)
        rec = {"pseed": ps, "cp": cppc["cp"], "pc": cppc["pc"], "n_ord": n_ord}
        for m in metrics:
            rec[f"cp_rank_{m}"] = within_set_rank(agg, m, cppc["cp"])
            rec[f"pc_rank_{m}"] = within_set_rank(agg, m, cppc["pc"])
            # random baseline value for this set = mean metric over NON-cp/pc orderings
            mask = ~agg["order"].isin([cppc["cp"], cppc["pc"]])
            rec[f"rand_mean_{m}"] = agg.loc[mask, m].mean()
            rec[f"cp_val_{m}"] = agg.loc[agg["order"] == cppc["cp"], m].values[0]
            rec[f"pc_val_{m}"] = agg.loc[agg["order"] == cppc["pc"], m].values[0]
        rows.append(rec)

    if not rows:
        raise SystemExit("No matching (aggregated + cppc) pairs found. "
                         f"missing/incomplete pseeds: {missing}")
    df = pd.DataFrame(rows)
    out_base = f"{args.results_dir}/cp_pc_comparison_{args.td_option}"
    df.to_csv(f"{out_base}.csv", index=False)
    print(f"{len(df)} sets compared"
          + (f"; missing {missing}" if missing else "") + "\n")

    # --- summary stats + figure ---
    fig, axes = plt.subplots(1, len(metrics), figsize=(6 * len(metrics), 5))
    if len(metrics) == 1:
        axes = [axes]
    for ax, m in zip(axes, metrics):
        cp_r = df[f"cp_rank_{m}"].dropna().values
        pc_r = df[f"pc_rank_{m}"].dropna().values
        exp_rand = (df["n_ord"].iloc[0] + 1) / 2.0      # expected rank of a random ordering
        # Wilcoxon vs the random expected rank (one-sample-ish via signed differences)
        try:
            w_cp = stats.wilcoxon(cp_r - exp_rand).pvalue
            w_pc = stats.wilcoxon(pc_r - exp_rand).pvalue
        except ValueError:
            w_cp = w_pc = float("nan")

        parts = ax.violinplot([cp_r, pc_r], showmeans=True)
        for b, c in zip(parts["bodies"], [C_CP, C_PC]):
            b.set_facecolor(c); b.set_alpha(0.6)
        ax.scatter(np.ones_like(cp_r) + np.random.uniform(-.05, .05, len(cp_r)), cp_r,
                   s=18, color=C_CP, zorder=3)
        ax.scatter(2 * np.ones_like(pc_r) + np.random.uniform(-.05, .05, len(pc_r)), pc_r,
                   s=18, color=C_PC, zorder=3)
        ax.axhline(exp_rand, ls="--", color=C_RND, label=f"random (E[rank]={exp_rand:.1f})")
        ax.set_xticks([1, 2]); ax.set_xticklabels(["cp", "pc"])
        ax.set_ylabel("within-set rank (1 = best)")
        ax.invert_yaxis()  # rank 1 at top
        ax.set_title(f"{m}\ncp mean rank {cp_r.mean():.2f} (p={w_cp:.3f}), "
                     f"pc {pc_r.mean():.2f} (p={w_pc:.3f})")
        ax.legend()

        print(f"[{m}]  expected random rank = {exp_rand:.2f}")
        print(f"   cp: mean rank {cp_r.mean():.2f} +/- {cp_r.std():.2f}  "
              f"| beats random in {(cp_r < exp_rand).mean()*100:.0f}% of sets  (Wilcoxon p={w_cp:.4f})")
        print(f"   pc: mean rank {pc_r.mean():.2f} +/- {pc_r.std():.2f}  "
              f"| beats random in {(pc_r < exp_rand).mean()*100:.0f}% of sets  (Wilcoxon p={w_pc:.4f})\n")

    fig.suptitle(f"cp / pc vs random across {len(df)} perturbation sets  ({args.td_option})")
    fig.tight_layout()
    fig.savefig(f"{out_base}.png", dpi=150)
    print(f"wrote {out_base}.csv and {out_base}.png")