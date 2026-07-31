"""
  modified from https://github.com/ComputationalRobotics/TRAC/blob/main/main.ipynb

I have made this code to DQN, since I was doing the same thing with AgarCL.
Since PPO is on-policy, I have not let the replay buffers persist across tasks, but I have an option.
This could be interesting to conduct results.

There was some termination/truncation discrepancy in the original code.
"""

import os, time
import math
import argparse
import random
import copy
import itertools
import csv

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import gymnasium as gym
import wandb


def _make_activation(name):
    return {
        "relu": lambda: nn.ReLU(),
        "l_relu": lambda: nn.LeakyReLU(0.01),
        "leaky_relu": lambda: nn.LeakyReLU(0.01),
        "tanh": lambda: nn.Tanh(),
        "gelu": lambda: nn.GELU(),
    }.get(name, lambda: nn.LeakyReLU(0.01))()


class QNetwork(nn.Module):
    """MLP Q-network matching the tutorial's DQN (two hidden layers of `hidden`).
    `scale_up_ratio` widens the hidden layers, mirroring the original widening knob."""
    def __init__(self, in_dim, n_actions, activation="relu",
                 scale_up_ratio=1, hidden=128, device="cpu"):
        super().__init__()
        h = hidden * scale_up_ratio
        self.net = nn.Sequential(
            nn.Linear(in_dim, h), _make_activation(activation),
            nn.Linear(h, h), _make_activation(activation),
            nn.Linear(h, n_actions),
        )
        self.device = device

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, capacity, obs_dim, device):
        self.capacity = capacity
        self.device = device
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int64)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.terminated = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0
        self.full = False

    def add(self, obs, action, reward, next_obs, terminated):
        i = self.pos
        self.obs[i] = obs
        self.next_obs[i] = next_obs
        self.actions[i] = action
        self.rewards[i] = reward
        self.terminated[i] = float(terminated)
        self.pos = (self.pos + 1) % self.capacity
        if self.pos == 0:
            self.full = True

    def __len__(self):
        return self.capacity if self.full else self.pos

    def reset(self):
        self.pos = 0
        self.full = False

    def sample(self, batch_size):
        idx = np.random.randint(0, len(self), size=batch_size)
        to = lambda a, dt: torch.as_tensor(a[idx], dtype=dt, device=self.device)
        return (
            to(self.obs, torch.float32),
            to(self.actions, torch.int64),
            to(self.rewards, torch.float32),
            to(self.next_obs, torch.float32),
            to(self.terminated, torch.float32),
        )


def compute_td_loss(q, q_target, batch, gamma, double_dqn):
    obs, act, rew, next_obs, term = batch
    q_vals = q(obs).gather(1, act.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        if double_dqn:
            next_act = q(next_obs).argmax(1, keepdim=True)
            next_q = q_target(next_obs).gather(1, next_act).squeeze(1)
        else:
            next_q = q_target(next_obs).max(1)[0]
        target = rew + gamma * (1.0 - term) * next_q
    return F.smooth_l1_loss(q_vals, target)


@torch.no_grad()
def soft_update(target, online, tau):
    """Polyak averaging: target <- tau*online + (1-tau)*target."""
    for tp, p in zip(target.parameters(), online.parameters()):
        tp.data.mul_(1.0 - tau).add_(p.data, alpha=tau)


def select_action(q, obs_scaled, eps, n_actions, device):
    if random.random() < eps:
        return random.randrange(n_actions)
    with torch.no_grad():
        t = torch.as_tensor(obs_scaled, dtype=torch.float32, device=device).unsqueeze(0)
        return int(q(t).argmax(1).item())


def get_peturbations(env_name, num_level, perturb_range):
    env = gym.make(env_name) 
    observation = env.reset()[0]
    random_perturbations = [
        np.random.normal(0, perturb_range, observation.shape) for _ in range(num_level)
    ]
    # random_perturbations[0] = np.zeros(observation.shape)  # first level is clean
    env.close()
    return random_perturbations


def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def perturbation_spec(env_name, level_num, obs_perturb_range, perturb_seed):

    return f'{env_name}_n{level_num}_p{float(obs_perturb_range)}_ps{perturb_seed}'


def load_or_make_perturbations(env_name, level_num, obs_perturb_range, perturb_seed,
                               cache_dir='perturbations'):
    import json
    spec = perturbation_spec(env_name, level_num, obs_perturb_range, perturb_seed)
    os.makedirs(cache_dir, exist_ok=True)
    npy = os.path.join(cache_dir, f'{spec}.npy')
    if os.path.exists(npy):
        arr = np.load(npy)
        return [arr[k] for k in range(arr.shape[0])], spec

    np.random.seed(perturb_seed)
    perts = get_peturbations(env_name, level_num, obs_perturb_range)
    arr = np.array(perts)
    tmp = f'{npy}.{os.getpid()}.tmp'          # atomic write (np.save appends .npy)
    np.save(tmp, arr)
    os.replace(tmp + '.npy', npy)
    jpath = os.path.join(cache_dir, f'{spec}.json')
    if not os.path.exists(jpath):
        with open(jpath, 'w') as f:
            json.dump({'env_name': env_name, 'level_num': level_num,
                       'obs_perturb_range': obs_perturb_range,
                       'perturb_seed': perturb_seed, 'shape': list(arr.shape)}, f, indent=2)
    return perts, spec


def evaluate_policy(q, env, perturbation, n_episodes, max_timesteps,
                    state_scale, n_actions, device):
    returns = []
    for _ in range(n_episodes):
        observation = env.reset()[0] + perturbation
        ep_ret = 0.0
        for t in range(max_timesteps):
            action = select_action(q, observation / state_scale, 0.0, n_actions, device)
            next_observation, reward, terminated, truncated, _ = env.step(action)
            observation = next_observation + perturbation
            ep_ret += reward
            if terminated or truncated or t == max_timesteps - 1:
                break
        returns.append(ep_ret)
    return float(np.mean(returns))


def run_one_ordering(perm, random_perturbations, args, device, experiment_name, seed):
    order_str = "".join(str(i) for i in perm)
    set_all_seeds(seed)

    state_scale = 1.0
    ordered_perts = [random_perturbations[i] for i in perm]  # same perts, reordered

    # --- env ---
    env = gym.make(args.env_name) 
    env.reset(seed=seed)
    observation = env.reset()[0]
    n_actions = env.action_space.n
    feature_dim = observation.size

    q_model = QNetwork(feature_dim, n_actions, activation=args.act_f,
                       scale_up_ratio=args.scale_up_ratio, device=device).to(device)
    q_target = copy.deepcopy(q_model).to(device)
    q_target.eval()
    for p in q_target.parameters():
        p.requires_grad_(False)
    buffer = ReplayBuffer(args.buffer_size, feature_dim, device)

    if args.opt == "base":
        optimizer = optim.AdamW(q_model.parameters(), lr=args.lr, amsgrad=True)
    else:
        raise NotImplementedError('- ERROR: Unknown optimizer.')

    group_name = f"{experiment_name}_order{order_str}"
    run_name = f"{group_name}_s{seed}"
    cfg = {**vars(args), "order": order_str, "order_tuple": list(perm),
           "seed": seed, "experiment": experiment_name}
    wandb.init(name=run_name, project='crl_dqn_control',
               entity='continualrl', group=group_name, job_type='ordering',
               config=cfg, save_code=True)
    wandb.define_metric("global_step")
    wandb.define_metric("*", step_metric="global_step")

    def epsilon(eps_step):
        return args.eps_end + (args.eps_start - args.eps_end) * math.exp(-eps_step / args.eps_decay)

    def gradient_update():
        loss_val = 0.0
        for _ in range(args.gradient_steps):
            batch = buffer.sample(args.batch_size)
            loss = compute_td_loss(q_model, q_target, batch, args.gamma, args.double_dqn)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(q_model.parameters(), 100)  # tutorial: clip to 100
            optimizer.step()
            soft_update(q_target, q_model, args.tau)  # tutorial: soft update every step
            loss_val = loss.item()
        return loss_val

    global_step_count = 0
    eps_step = 0
    average_reward = 0.0  
    total_episodes = 0
    ite = 0               
    last_loss = 0.0

    episode_mode = args.episodes_per_level and args.episodes_per_level > 0
    legacy_level_steps = args.level_switch * args.iteration_steps  # step-mode only
    ordering_start = time.time()

    for level in range(args.level_num):
        random_perturbation = ordered_perts[level]
        if not args.reuse_buffer_across_levels:
            buffer.reset()
        if args.reset_eps_on_switch:
            eps_step = 0

        level_episode_count = 0
        level_step_count = 0
        chunk_returns, chunk_steps, chunk_budget = [], [], 0

        level_done = False
        while not level_done:
            # ---- one full episode (runs to termination/truncation/cap) ----
            observation = env.reset()[0] + random_perturbation
            ep_ret, ep_len = 0.0, 0
            for t in range(args.max_timesteps):
                eps = epsilon(eps_step)
                action = select_action(q_model, observation / state_scale,
                                        eps, n_actions, device)

                next_observation, reward, terminated, truncated, _ = env.step(action)
                next_observation = next_observation + random_perturbation

                buffer.add(observation / state_scale, action, reward,
                           next_observation / state_scale, terminated)

                observation = next_observation
                average_reward += reward
                ep_ret += reward
                ep_len += 1
                global_step_count += 1
                eps_step += 1
                level_step_count += 1
                chunk_budget += 1

                if (len(buffer) >= args.learning_starts
                        and global_step_count % args.train_freq == 0):
                    last_loss = gradient_update()

                if terminated or truncated or t == args.max_timesteps - 1:
                    break

            total_episodes += 1
            level_episode_count += 1
            chunk_returns.append(ep_ret)
            chunk_steps.append(ep_len)

            # RAW, per-episode point (no averaging). This is the unsmoothed curve.
            wandb.log({
                'global_step': global_step_count,
                'episode/return': ep_ret,
                'episode/length': ep_len,
                'episode/index': total_episodes,
                'episode/in_level': level_episode_count,
                'stats/epsilon': epsilon(eps_step),
                'stats/level': level,
            })

            if episode_mode:
                level_done = level_episode_count >= args.episodes_per_level
            else:
                level_done = level_step_count >= legacy_level_steps

            if chunk_budget >= args.iteration_steps or level_done:
                ite += 1
                mean_rewards = float(np.mean(chunk_returns))
                mean_steps = float(np.mean(chunk_steps))

                if episode_mode:
                    frac = total_episodes / (args.level_num * args.episodes_per_level)
                else:
                    frac = global_step_count / (args.level_num * legacy_level_steps)
                frac = min(max(frac, 1e-9), 1.0)
                elapsed = time.time() - ordering_start
                sps = global_step_count / max(elapsed, 1e-9)
                eta = elapsed * (1.0 - frac) / frac

                ep_tag = (f'{level_episode_count}/{args.episodes_per_level}' if episode_mode
                          else f'{level_episode_count}')
                print(f'  [s{seed} order {order_str}] level {level} ep {ep_tag} '
                      f'(chunk {ite}), Avg Return: {mean_rewards:.2f}, '
                      f'Avg Step: {mean_steps:.1f}, Q Loss: {last_loss:.4f}, '
                      f'eps: {epsilon(eps_step):.3f} | {sps:.0f} steps/s, '
                      f'{elapsed:.0f}s elapsed, ETA {eta:.0f}s ({frac*100:.0f}%)')
                wandb.log({
                    'global_step': global_step_count,
                    'itr_mean_return': mean_rewards,
                    'itr_mean_step': mean_steps,
                    'stats/q_loss': last_loss,
                    'stats/buffer_size': len(buffer),
                    'stats/level': level,
                    'perf/steps_per_sec': sps,
                    'perf/eta_sec': eta,
                    'perf/elapsed_sec': elapsed,
                })

                chunk_returns, chunk_steps, chunk_budget = [], [], 0


    mean_episodic_return = average_reward / max(1, total_episodes)

    # --------------------------- forgetting evaluation --------------------------- #
    eval_returns = []
    for env_idx in range(args.level_num):
        avg_ret = evaluate_policy(q_model, env, random_perturbations[env_idx],
                                  args.eval_episodes, args.max_timesteps,
                                  state_scale, n_actions, device)
        eval_returns.append(avg_ret)
        print(f'  [s{seed} order {order_str}] eval env{env_idx} '
              f'(trained at position {perm.index(env_idx)}): {avg_ret:.2f}')
        
    wandb.run.summary['mean_episodic_return'] = mean_episodic_return
    wandb.run.summary['total_episodes'] = total_episodes
    for env_idx, r in enumerate(eval_returns):
        wandb.run.summary[f'eval/env{env_idx}_return'] = r
    wandb.run.summary['eval/mean_return'] = float(np.mean(eval_returns))
    wandb.run.summary['eval/last_task_return'] = eval_returns[perm[-1]]
    wandb.run.summary['eval/first_task_return'] = eval_returns[perm[0]]

    env.close()
    wandb.finish()
    ordering_time = time.time() - ordering_start
    print(f'  [s{seed} order {order_str}] DONE in {ordering_time:.0f}s '
          f'({total_episodes} episodes, {global_step_count} env steps, '
          f'{global_step_count/max(ordering_time,1e-9):.0f} steps/s)')
    return mean_episodic_return, eval_returns


if __name__ == "__main__":
    start_time = time.time()

    parser = argparse.ArgumentParser()
    # --- shared with the original harness ---
    parser.add_argument('--env_name', type=str, default='CartPole-v1',
                        help='Acrobot-v1, CartPole-v1, LunarLander-v2 (all discrete)')
    parser.add_argument('--obs_perturb_range', type=float, default=2)
    parser.add_argument('--level_num', type=int, default=5)
    parser.add_argument('--level_switch', type=int, default=100,
                        help='iterations per level (LEGACY step-mode only; used when '
                             '--episodes_per_level 0)')
    parser.add_argument('--episodes_per_level', type=int, default=300,
                        help='end each level after exactly this many completed episodes '
                             '(episode-based switching, recommended). Set 0 to fall back to '
                             'the legacy step budget = level_switch * iteration_steps.')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2,3,4,5,6,7,8,9],
                        help='seed list; defines (ordering x seed) job grid. e.g. --seeds 0 1 2')
    parser.add_argument('--gpu_no', type=str, default='0')
    parser.add_argument("--use_cluster", default=False, action='store_true')
    parser.add_argument('--opt', type=str, default='base', help='base (AdamW+amsgrad) | TRAC')
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--scale_up_ratio', type=int, default=1)
    parser.add_argument('--act_f', type=str, default='relu')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--iteration_steps', type=int, default=5 * 1000,
                        help='logging cadence: flush one smoothed aggregate every this many '
                             'env steps (does NOT affect learning or, in episode mode, level length)')
    parser.add_argument('--max_timesteps', type=int, default=500,
                        help='per-episode step cap (forces truncation)')

    # --- DQN specific (tutorial-aligned defaults) ---
    parser.add_argument('--buffer_size', type=int, default=10_000)
    parser.add_argument('--learning_starts', type=int, default=128,
                        help='start learning once the buffer holds >= this many (== batch in tutorial)')
    parser.add_argument('--train_freq', type=int, default=1, help='gradient step every N env steps')
    parser.add_argument('--gradient_steps', type=int, default=1, help='gradient steps per update')
    parser.add_argument('--tau', type=float, default=5e-3,
                        help='Polyak coeff for soft target updates '
                             '(target <- tau*online + (1-tau)*target), applied every grad step')
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--eps_start', type=float, default=0.9)
    parser.add_argument('--eps_end', type=float, default=0.01)
    parser.add_argument('--eps_decay', type=float, default=2500,
                        help='exp epsilon time-constant in ENV STEPS: '
                             'eps = eps_end + (eps_start-eps_end)*exp(-eps_step/eps_decay)')
    parser.add_argument('--double_dqn', default=False, action='store_true',
                        help='use Double DQN (default OFF = vanilla DQN, like the tutorial)')
    parser.add_argument('--no_double_dqn', dest='double_dqn', action='store_false')

    # --- continual / evaluation ---
    parser.add_argument('--reuse_buffer_across_levels', default=False, action='store_true',
                        help='keep one persistent replay buffer across level switches '
                             '(default: clear the buffer on each switch)')
    parser.add_argument('--reset_eps_on_switch', default=True, action='store_true',
                        help='restart epsilon schedule on each level switch (re-explore)')
    parser.add_argument('--no_reset_eps_on_switch', dest='reset_eps_on_switch',
                        action='store_false')
    parser.add_argument('--eval_episodes', type=int, default=5,
                        help='greedy episodes per env for the forgetting eval')
    parser.add_argument('--resample_perturbations_per_seed', default=False, action='store_true',
                        help='draw a FRESH perturbation set for every training seed. Default: '
                             'the environments (perturbations) are FIXED across seeds, drawn '
                             'once from --perturb_seed.')
    parser.add_argument('--perturb_seed', type=int, default=0,
                        help='seed defining the (fixed) perturbation set / environment '
                             'realization. Vary it to test a different set of environments.')
    parser.add_argument('--perturb_seeds', type=int, nargs='+', default=None,
                        help='list of perturbation-set seeds for the scaled array (e.g. 0..29). '
                             'When set, the array index spans perturb_seeds x orderings x seeds.')
    parser.add_argument('--array_task_id', type=int, default=1,
                        help='SLURM array index. If >=0, run ONLY the single (ordering, seed) '
                             'at this index (= array_task_id mapped over orderings x seeds) and '
                             'write one CSV part. If <0, run the full sweep locally.')
    args = parser.parse_args()

    print('- cuda available:', torch.cuda.is_available())
    if not args.use_cluster:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_no
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('- GPU/CPU device:', device)
    torch.backends.cudnn.deterministic = True

    env_tag = 'envRS' if args.resample_perturbations_per_seed else f'env{args.perturb_seed}'
    experiment_name = (f'{args.env_name}l{args.level_num}s{args.level_switch}'
                       f'p{float(args.obs_perturb_range)}_dqn_{args.opt}_{env_tag}')
    os.makedirs('perturbations', exist_ok=True)

    fixed_perturbations = None
    pert_spec = None
    if not args.resample_perturbations_per_seed:
        # shared cache: same file used by train_experts.py and td_transfer.py
        fixed_perturbations, pert_spec = load_or_make_perturbations(
            args.env_name, args.level_num, args.obs_perturb_range, args.perturb_seed)

    # orderings = list(itertools.permutations(range(args.level_num)))
    orderings = [tuple(range(args.level_num))]   # ONE ordering: (0,1,2,...,level_num-1)
    print(orderings)
    pseeds = args.perturb_seeds if args.perturb_seeds else [args.perturb_seed]

    def exp_name_for(pseed):
        return (f'{args.env_name}l{args.level_num}s{args.level_switch}'
                f'p{float(args.obs_perturb_range)}_dqn_{args.opt}_env{pseed}')

    def perts_for_seed(seed):
        if args.resample_perturbations_per_seed:
            np.random.seed(seed)
            return get_peturbations(args.env_name, args.level_num, args.obs_perturb_range)
        return fixed_perturbations


    if args.array_task_id >= 0:
        n_o, n_s = len(orderings), len(args.seeds)
        per_set = n_o * n_s
        total_tasks = len(pseeds) * per_set
        if args.array_task_id >= total_tasks:
            raise SystemExit(f'array_task_id {args.array_task_id} out of range (total = '
                             f'{total_tasks} = {len(pseeds)} pert-sets x {n_o} orderings x {n_s} seeds)')
        pidx, rem = divmod(args.array_task_id, per_set)
        order_idx, seed_idx = divmod(rem, n_s)
        this_pseed = pseeds[pidx]
        perm = orderings[order_idx]
        seed = args.seeds[seed_idx]
        order_str = "-".join(str(i) for i in perm)
        exp_name = exp_name_for(this_pseed)
        print(f'[task {args.array_task_id}/{total_tasks}] pset {this_pseed}, '
              f'ordering {perm}, seed {seed}')

        # fixed perturbations for THIS set (shared cache, keyed by this_pseed)
        perts, _ = load_or_make_perturbations(
            args.env_name, args.level_num, args.obs_perturb_range, this_pseed)
        mean_ret, eval_returns = run_one_ordering(
            perm, perts, args, device, exp_name, seed)

        parts_dir = f'results/{exp_name}/parts'
        os.makedirs(parts_dir, exist_ok=True)
        part_path = f'{parts_dir}/{order_str}_s{seed}.csv'
        with open(part_path, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['order', 'seed', 'mean_episodic_return']
                       + [f'eval_env{i}' for i in range(args.level_num)])
            w.writerow([order_str, seed, f'{mean_ret:.6f}']
                       + [f'{r:.6f}' for r in eval_returns])
        print(f'- wrote {part_path}')
        print('Running time: ', time.time() - start_time)
        raise SystemExit(0)

    total_runs = len(orderings) * len(args.seeds)
    print(f'- {len(orderings)} orderings x {len(args.seeds)} seeds = {total_runs} runs')
    print(f'- orderings: {orderings}')
    print(f'- seeds: {args.seeds}')

    # --- per-run CSV (one row per ordering x seed), written incrementally ---
    os.makedirs('results', exist_ok=True)
    csv_path = f'results/{experiment_name}_results.csv'
    eval_cols = [f'eval_env{i}' for i in range(args.level_num)]
    csv_file = open(csv_path, 'w', newline='')
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(['order', 'seed', 'mean_episodic_return'] + eval_cols)
    csv_file.flush()

    results = {}  # (seed, perm) -> (mean_episodic_return, eval_returns)
    for seed in args.seeds:
        random_perturbations = perts_for_seed(seed)
        if args.resample_perturbations_per_seed:
            np.save(f'perturbations/{experiment_name}_s{seed}_perturbations.npy', random_perturbations)

        for perm in orderings:
            print(f'\n============= seed {seed} | ordering {perm} =============')
            mean_ret, eval_returns = run_one_ordering(
                perm, random_perturbations, args, device, experiment_name, seed)
            results[(seed, perm)] = (mean_ret, eval_returns)

            # order as "0-1-2" (hyphenated so spreadsheets don't drop leading zeros)
            order_str = "-".join(str(i) for i in perm)
            csv_writer.writerow([order_str, seed, f'{mean_ret:.6f}']
                                + [f'{r:.6f}' for r in eval_returns])
            csv_file.flush()

    csv_file.close()
    print(f'\n- wrote per-run results to {csv_path}')

    # --- aggregate across seeds, per ordering ---
    print('\n==================== SUMMARY (mean +/- std over seeds) ====================')
    print(f'{"order":>8} | {"mean_episodic_return":>24} | per-env eval return (mean over seeds)')
    for perm in orderings:
        ret = np.array([results[(s, perm)][0] for s in args.seeds])
        evals = np.array([results[(s, perm)][1] for s in args.seeds])  # (n_seeds, level_num)
        mean_evals = evals.mean(axis=0)
        ev = ", ".join(f'env{i}:{m:.1f}' for i, m in enumerate(mean_evals))
        print(f'{"".join(map(str, perm)):>8} | {ret.mean():>12.2f} +/- {ret.std():<7.2f} | {ev}')

    print('==========================================================================')
    print('Exp done.')
    print('Running time: ', time.time() - start_time)