#!/usr/bin/env python3
"""
Train ONE independent DQN expert per env (single task, no level switching) and
checkpoint the best greedy policy for each. These experts are ORDER-INDEPENDENT
(unlike checkpoints from a continual run), so the TD-transfer matrix built from
them is a property of the env SET.

Shares the perturbation cache with the continual experiment via
load_or_make_perturbations(...), keyed by (env_name, level_num, range, perturb_seed),
so both experiments use the IDENTICAL envs.

Experts are written to:   experts/<pert_spec>/expert_env<k>_s<seed>.pt

Usage (match env_name/level_num/obs_perturb_range/perturb_seed to your continual run):
    python train_experts.py --env_name CartPole-v1 --level_num 3 \
        --obs_perturb_range 2 --perturb_seed 0 --seed 0 --episodes 600
"""

import os
import time
import math
import copy
import argparse
import numpy as np
import torch
import torch.optim as optim
import gymnasium as gym

from dqn_main import (QNetwork, ReplayBuffer, compute_td_loss, soft_update,
                      select_action, evaluate_policy, set_all_seeds,
                      load_or_make_perturbations)


def train_one_env(env_name, perturbation, args, device, seed):
    """Train a fresh DQN on (base env + perturbation); return best-greedy state_dict."""
    set_all_seeds(seed)
    state_scale = 1.0
    env = gym.make(env_name)
    env.reset(seed=seed)
    obs = env.reset()[0]
    n_actions = env.action_space.n
    feat = obs.size

    q = QNetwork(feat, n_actions, activation=args.act_f,
                 scale_up_ratio=args.scale_up_ratio, device=device).to(device)
    qt = copy.deepcopy(q).to(device); qt.eval()
    for p in qt.parameters():
        p.requires_grad_(False)
    buf = ReplayBuffer(args.buffer_size, feat, device)
    opt = optim.AdamW(q.parameters(), lr=args.lr, amsgrad=True)

    def eps_fn(s):
        return max(args.eps_end,
                   args.eps_end + (args.eps_start - args.eps_end) * math.exp(-s / args.eps_decay))

    def grad_update():
        last = 0.0
        for _ in range(args.gradient_steps):
            batch = buf.sample(args.batch_size)
            loss = compute_td_loss(q, qt, batch, args.gamma, args.double_dqn)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_value_(q.parameters(), 100)
            opt.step(); soft_update(qt, q, args.tau)
            last = loss.item()
        return last

    best_ret, best_state = float('-inf'), None
    gstep, eps_step = 0, 0
    for ep in range(args.episodes):
        o = env.reset()[0] + perturbation
        for t in range(args.max_timesteps):
            a = select_action(q, o / state_scale, eps_fn(eps_step), n_actions, device)
            no, r, term, trunc, _ = env.step(a); no = no + perturbation
            buf.add(o / state_scale, a, r, no / state_scale, term)
            o = no; gstep += 1; eps_step += 1
            if len(buf) >= args.learning_starts and gstep % args.train_freq == 0:
                grad_update()
            if term or trunc or t == args.max_timesteps - 1:
                break
        if ep % args.eval_every == 0 or ep == args.episodes - 1:
            g = evaluate_policy(q, env, perturbation, args.eval_episodes,
                                args.max_timesteps, state_scale, n_actions, device)
            if g > best_ret:
                best_ret = g
                best_state = copy.deepcopy(q.state_dict())
                print(f'    ep {ep:4d}: new best greedy return {g:.1f}')
    env.close()
    return best_state, best_ret, feat, n_actions


if __name__ == "__main__":
    t0 = time.time()
    ap = argparse.ArgumentParser()
    # --- env identity (MUST match the continual run to share envs) ---
    ap.add_argument('--env_name', type=str, default='CartPole-v1')
    ap.add_argument('--level_num', type=int, default=3)
    ap.add_argument('--obs_perturb_range', type=float, default=2)
    ap.add_argument('--perturb_seed', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0, help='training seed for the experts')
    # --- training budget / DQN hyperparams (tutorial-aligned) ---
    ap.add_argument('--episodes', type=int, default=600, help='episodes per expert')
    ap.add_argument('--eval_every', type=int, default=10)
    ap.add_argument('--eval_episodes', type=int, default=10)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--batch_size', type=int, default=128)
    ap.add_argument('--buffer_size', type=int, default=10_000)
    ap.add_argument('--learning_starts', type=int, default=128)
    ap.add_argument('--train_freq', type=int, default=1)
    ap.add_argument('--gradient_steps', type=int, default=1)
    ap.add_argument('--tau', type=float, default=5e-3)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--eps_start', type=float, default=0.9)
    ap.add_argument('--eps_end', type=float, default=0.01)
    ap.add_argument('--eps_decay', type=float, default=2500)
    ap.add_argument('--act_f', type=str, default='relu')
    ap.add_argument('--scale_up_ratio', type=int, default=1)
    ap.add_argument('--double_dqn', default=False, action='store_true')
    ap.add_argument('--max_timesteps', type=int, default=500)
    ap.add_argument('--gpu_no', type=str, default='0')
    ap.add_argument('--use_cluster', default=False, action='store_true')
    args = ap.parse_args()

    if not args.use_cluster:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_no
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('- device:', device)

    # shared envs (same file as the continual experiment)
    perts, pert_spec = load_or_make_perturbations(
        args.env_name, args.level_num, args.obs_perturb_range, args.perturb_seed)
    print(f'- perturbation set: {pert_spec}  ({len(perts)} envs)')

    ckpt_dir = f'experts/{pert_spec}'
    os.makedirs(ckpt_dir, exist_ok=True)

    for k in range(args.level_num):
        print(f'\n=== training expert for env{k} ===')
        state, ret, feat, n_actions = train_one_env(args.env_name, perts[k], args, device, args.seed)
        path = f'{ckpt_dir}/expert_env{k}_s{args.seed}.pt'
        torch.save({'state_dict': state, 'env_idx': k, 'return': float(ret),
                    'feature_dim': feat, 'n_actions': n_actions,
                    'act_f': args.act_f, 'scale_up_ratio': args.scale_up_ratio,
                    'env_name': args.env_name, 'perturb_seed': args.perturb_seed,
                    'pert_spec': pert_spec}, path)
        print(f'  saved {path}  (best greedy return {ret:.1f})')

    print(f'\nAll experts in {ckpt_dir}.  Running time: {time.time()-t0:.0f}s')