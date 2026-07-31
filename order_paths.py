#!/usr/bin/env python3
"""
Core-periphery (cp) and periphery-core (pc) orderings from the TD-transfer matrix.

The TD matrix is a DISsimilarity (high TD error = tasks transfer poorly). We turn it
into a similarity rho in [0,1] (rho = 1 - normalized TD), then apply the same
peri_core_order logic used in the representation-similarity / optimal-learn-order work:

  center_ham[i] = sum_{j != i} (1 - rho[i][j])   # total transfer-distance of env i
  cp_perm = envs sorted by center_ham ASCENDING   (most central / core first)
  pc_perm = envs sorted by center_ham DESCENDING  (most peripheral first)

If you pass --aggregated, it also reports where cp/pc land among ALL orderings in
your continual results (the actual hypothesis test).

Usage:
  python order_paths.py results/CartPole-v1_n3_p2.0_ps0_s0_td_option1.csv
  python order_paths.py results/..._td_option1.csv \
      --aggregated results/CartPole-v1l3s100p2.0_dqn_base_env0_aggregated.csv
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_CP, C_PC = "#3b6fb6", "#d1495b"


def peri_core_order(num_task, rho_matrix):
    """Your function, verbatim in logic (also returns center_ham for plotting)."""
    center_ham_list = []
    for i in range(num_task):
        center_ham = 0
        for j in range(num_task):
            if np.abs(j - i) > 0.5:           # j != i
                center_ham += 1 - rho_matrix[i][j]
        center_ham_list.append(center_ham)
    indexed_list = list(enumerate(center_ham_list))
    cp_sorted_list = sorted(indexed_list, key=lambda x: x[1])            # core-periphery
    cp_perm = [x[0] for x in cp_sorted_list]
    pc_sorted_list = sorted(indexed_list, key=lambda x: x[1], reverse=True)  # periphery-core
    pc_perm = [x[0] for x in pc_sorted_list]
    return cp_perm, pc_perm, center_ham_list


def td_to_similarity(M, symmetrize=False):
    """dissimilarity (TD error) -> similarity rho in [0,1]; diagonal = 1.
    Default keeps the matrix ASYMMETRIC: rho[i][j] reflects the directional transfer
    from the row's perspective, so center_ham[i] (a row sum) measures how env i's
    value function transfers OUT to the other envs' data."""
    D = M.astype(float).copy()
    if symmetrize:
        D = 0.5 * (D + D.T)
    off = ~np.eye(D.shape[0], dtype=bool)
    dmin, dmax = D[off].min(), D[off].max()
    Dn = np.zeros_like(D)
    Dn[off] = (D[off] - dmin) / (dmax - dmin + 1e-12)
    rho = 1.0 - Dn
    np.fill_diagonal(rho, 1.0)
    return rho


def load_td_matrix(path):
    # td_transfer.py writes a header line then n numeric rows
    M = np.genfromtxt(path, delimiter=",", skip_header=1)
    return np.atleast_2d(M)


def draw_path(ax, perm, y, label, color):
    for k, env in enumerate(perm):
        ax.scatter(k, y, s=900, color=color, zorder=3)
        ax.text(k, y, f"env{env}", ha="center", va="center", color="white",
                fontweight="bold", fontsize=10, zorder=4)
        if k > 0:
            ax.annotate("", xy=(k - 0.28, y), xytext=(k - 1 + 0.28, y),
                        arrowprops=dict(arrowstyle="-|>", color=color, lw=2))
    ax.text(-0.8, y, label, ha="right", va="center", fontsize=11, fontweight="bold")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("td_csv", help="TD matrix csv from td_transfer.py (option1 or option2)")
    ap.add_argument("--symmetrize", action="store_true",
                    help="symmetrize as (M+M.T)/2 before building rho "
                         "(default: keep the raw asymmetric directional matrix)")
    ap.add_argument("--aggregated", default=None,
                    help="continual aggregated csv to rank cp/pc against all orderings")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    M = load_td_matrix(args.td_csv)
    n = M.shape[0]
    rho = td_to_similarity(M, symmetrize=args.symmetrize)
    cp_perm, pc_perm, center_ham = peri_core_order(n, rho)
    cp_str = "-".join(map(str, cp_perm))
    pc_str = "-".join(map(str, pc_perm))

    print(f"center_ham (transfer-distance per env): "
          f"{ {i: round(c, 3) for i, c in enumerate(center_ham)} }")
    print(f"cp (core->periphery): {cp_str}")
    print(f"pc (periphery->core): {pc_str}")

    out = args.out or os.path.splitext(args.td_csv)[0] + "_cppc"

    # ---- Fig: similarity heatmap | peripherality bar | the two paths ----
    fig = plt.figure(figsize=(13, 4.5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.3], wspace=0.35)

    ax0 = fig.add_subplot(gs[0])
    im = ax0.imshow(rho, cmap="viridis", vmin=0, vmax=1)
    ax0.set_xticks(range(n)); ax0.set_yticks(range(n))
    ax0.set_xticklabels([f"env{j}" for j in range(n)])
    ax0.set_yticklabels([f"env{i}" for i in range(n)])
    for i in range(n):
        for j in range(n):
            ax0.text(j, i, f"{rho[i, j]:.2f}", ha="center", va="center",
                     color="white" if rho[i, j] < 0.6 else "black", fontsize=8)
    ax0.set_title("similarity rho (1 - norm TD)")
    fig.colorbar(im, ax=ax0, fraction=0.046)

    ax1 = fig.add_subplot(gs[1])
    order_by_periph = np.argsort(center_ham)
    ax1.barh(range(n), [center_ham[i] for i in order_by_periph], color="#6c757d")
    ax1.set_yticks(range(n)); ax1.set_yticklabels([f"env{i}" for i in order_by_periph])
    ax1.set_xlabel("center_ham (transfer-distance)")
    ax1.set_title("core (top) -> periphery (bottom)")
    ax1.invert_yaxis()

    ax2 = fig.add_subplot(gs[2])
    draw_path(ax2, cp_perm, 1.0, "cp", C_CP)
    draw_path(ax2, pc_perm, 0.0, "pc", C_PC)
    ax2.set_xlim(-1.0, n - 0.5); ax2.set_ylim(-0.6, 1.6)
    ax2.axis("off")
    ax2.set_title("predicted learning paths")

    fig.suptitle(f"Core-periphery orderings from TD transfer   "
                 f"cp={cp_str}   pc={pc_str}", fontsize=12)
    fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}.png")

    # ---- optional: where do cp / pc land in the empirical continual results? ----
    if args.aggregated and os.path.exists(args.aggregated):
        agg = pd.read_csv(args.aggregated)
        agg["order"] = agg["order"].astype(str)
        metrics = [m for m in ["mean_episodic_return_mean", "retention_mean"]
                   if m in agg.columns]
        print(f"\nRanking among {len(agg)} orderings (1 = best):")
        for metric in metrics:
            ranked = agg.sort_values(metric, ascending=False).reset_index(drop=True)
            rank = {o: i + 1 for i, o in enumerate(ranked["order"])}
            print(f"  by {metric}:")
            for tag, s in [("cp", cp_str), ("pc", pc_str)]:
                if s in rank:
                    val = agg.loc[agg["order"] == s, metric].values[0]
                    print(f"     {tag} = {s:>10}  -> rank {rank[s]:>2}/{len(agg)}  ({metric.split('_')[0]}={val:.1f})")
                else:
                    print(f"     {tag} = {s:>10}  -> not found in aggregated csv")