#!/usr/bin/env python3
"""
Build the NxN TD-error transfer matrices between per-env expert policies.

Experts are the checkpoints written by  main_dqn.py --save_experts
    checkpoints/<exp>/expert_env<k>_s<seed>.pt
(one per env index k = perturbation index, for a chosen seed).

Convention: rows i = the env whose expert Q-function is EVALUATED,
            cols j = the env the DATA comes from.

  Option 1  (value transfer on the target's own distribution):
      data = expert_j rolled out in env_j ;  TD error of Q_i on it.
      M1[i, j] = mean | r + gamma*(1-term)*max_a Q_i(s',a) - Q_i(s,a) |
  Option 2  (deploy the source expert in the target env):
      data = expert_i rolled out in env_j ;  TD error of Q_i on it.

Diagonals are identical in both (expert_i in env_i, evaluated by Q_i) and small.

Usage:
    python td_transfer.py --experiment CartPole-v1l3s100p2.0_dqn_base_env0 --seed 0
"""
import os
import argparse
import numpy as np
import torch
import gymnasium as gym

from dqn_main import (QNetwork, get_peturbations, set_all_seeds, select_action,
                      load_or_make_perturbations, perturbation_spec)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_expert(path, device):
    ck = torch.load(path, map_location=device)
    q = QNetwork(ck['feature_dim'], ck['n_actions'], activation=ck['act_f'],
                 scale_up_ratio=ck['scale_up_ratio'], device=device).to(device)
    q.load_state_dict(ck['state_dict'])
    q.eval()
    return q, ck


@torch.no_grad()
def collect(policy_q, env, perturbation, n_episodes, max_t, eps,
            n_actions, device, state_scale=1.0):
    O, A, R, NO, T = [], [], [], [], []
    for _ in range(n_episodes):
        obs = env.reset()[0] + perturbation
        for t in range(max_t):
            a = select_action(policy_q, obs / state_scale, eps, n_actions, device)
            no, r, term, trunc, _ = env.step(a)
            no = no + perturbation
            O.append(obs / state_scale); A.append(a); R.append(r)
            NO.append(no / state_scale); T.append(float(term))
            obs = no
            if term or trunc or t == max_t - 1:
                break
    to = lambda x, dt: torch.as_tensor(np.array(x), dtype=dt, device=device)
    return (to(O, torch.float32), to(A, torch.int64), to(R, torch.float32),
            to(NO, torch.float32), to(T, torch.float32))


@torch.no_grad()
def td_abs(Q, data, gamma):
    obs, act, rew, nobs, term = data
    q = Q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
    nq = Q(nobs).max(1)[0]
    target = rew + gamma * (1.0 - term) * nq
    return float((target - q).abs().mean().item())


def save_matrix(M, labels, title, path):
    n = M.shape[0]
    fig, ax = plt.subplots(figsize=(1.6 * n + 2, 1.6 * n + 1.5))
    im = ax.imshow(M, cmap="magma")
    ax.set_xticks(range(n)); ax.set_xticklabels([f"data env{j}" for j in range(n)])
    ax.set_yticks(range(n)); ax.set_yticklabels([f"Q env{i}" for i in range(n)])
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center",
                    color="white" if M[i, j] < M.max() * 0.6 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, label="mean |TD error|")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument('--env_name', type=str, default='CartPole-v1')
    ap.add_argument('--level_num', type=int, default=3)
    ap.add_argument('--obs_perturb_range', type=float, default=2)
    ap.add_argument('--perturb_seed', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0, help="which experts' seed to load")
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--collect_episodes', type=int, default=20,
                    help='episodes of data collected per cell')
    ap.add_argument('--collect_eps', type=float, default=0.0,
                    help='exploration during data collection (0 = pure expert)')
    ap.add_argument('--max_timesteps', type=int, default=500)
    ap.add_argument('--gpu_no', type=str, default='0')
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_all_seeds(args.seed)

    # Same shared env set as the continual + expert runs (loaded from the cache).
    perts, pert_spec = load_or_make_perturbations(
        args.env_name, args.level_num, args.obs_perturb_range, args.perturb_seed)

    env = gym.make(args.env_name)
    env.reset(seed=args.seed)
    n_actions = env.action_space.n
    n = args.level_num

    # --- load the N independent experts (from train_experts.py) ---
    ckpt_dir = f'experts/{pert_spec}'
    experts = []
    for k in range(n):
        p = f'{ckpt_dir}/expert_env{k}_s{args.seed}.pt'
        if not os.path.exists(p):
            raise SystemExit(f'missing expert checkpoint: {p}\n'
                             f'(run train_experts.py with matching env identity + seed first)')
        q, ck = load_expert(p, device)
        experts.append(q)
        print(f'loaded expert env{k} (train return {ck["return"]:.1f}) from {p}')

    ce, ceps, mt, sc = args.collect_episodes, args.collect_eps, args.max_timesteps, 1.0

    # ---- Option 1: data from expert_j in env_j (collect once per j, reuse for all i) ----
    data1 = {j: collect(experts[j], env, perts[j], ce, mt, ceps, n_actions, device, sc)
             for j in range(n)}
    M1 = np.array([[td_abs(experts[i], data1[j], args.gamma) for j in range(n)]
                   for i in range(n)])

    # ---- Option 2: data from expert_i in env_j (collect per (i, j)) ----
    M2 = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            data = collect(experts[i], env, perts[j], ce, mt, ceps, n_actions, device, sc)
            M2[i, j] = td_abs(experts[i], data, args.gamma)

    env.close()

    # --- save CSV + heatmaps ---
    os.makedirs('results', exist_ok=True)
    base = f'results/{pert_spec}_s{args.seed}_td'
    labels = [f'env{k}' for k in range(n)]
    hdr = 'Q_env\\data_env,' + ','.join(labels)
    for tag, M in [('option1', M1), ('option2', M2)]:
        np.savetxt(f'{base}_{tag}.csv', M, delimiter=',',
                   header=hdr, comments='', fmt='%.6f')
        save_matrix(M, labels,
                    f'TD-error transfer ({tag})\nrow=Q env, col=data env, seed {args.seed}',
                    f'{base}_{tag}.png')

    np.set_printoptions(precision=3, suppress=True)
    print('\nOption 1  (Q_i on expert_j-in-env_j data):\n', M1)
    print('\nOption 2  (Q_i on expert_i-in-env_j data):\n', M2)
    print(f'\nwrote {base}_option1.csv/.png and {base}_option2.csv/.png')
    # quick derived summary: how "transferable" each env's value fn is (off-diag mean)
    for name, M in [('opt1', M1), ('opt2', M2)]:
        offdiag = (M.sum(axis=1) - np.diag(M)) / max(1, n - 1)
        print(f'{name} off-diagonal mean per Q-env (value staleness off its own env):',
              np.round(offdiag, 3))