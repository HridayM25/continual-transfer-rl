"""
modified from https://github.com/ComputationalRobotics/TRAC/blob/main/main.ipynb
"""
import sys
import os, time
import argparse
import gymnasium as gym
import random
import copy

import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from trac_optimizer import start_trac
import csv

from networks import PolicyNetwork, ValueNetwork
from basic_utils import Episode, History, train_combined_networks_invest
import matplotlib.pyplot as plt
import itertools
import wandb

def evaluate_env(policy_model, env,perturbation, max_episodes=10, max_timesteps=400):
    observation = env.reset()[0]
    observation += perturbation
    episode_reward = 0
    max_timesteps = 400
    episodes_reward = []

    for episodes in range(max_episodes):
        for timestep in range(max_timesteps):
            action, _ = policy_model.sample_action(observation)
            observation, reward, done, _, _ = env.step(action)
            episode_reward += reward
            if done:
                break
        episodes_reward.append(episode_reward)

    return np.mean(episodes_reward)

def get_dormant_neurons_ratio(activations):
    threshold = 1e-2
    dormant_ratio= 0

    for layer in range(len(activations)):

        batch_size, number_of_neurons = activations[layer].shape
        dormant_neurons = (activations[layer].abs()<threshold).sum() / batch_size
        # print("The dormant neurons are ", dormant_neurons.item(), "out of ", number_of_neurons, " neurons in layer ", layer)
        dormant_ratio += dormant_neurons.item() / number_of_neurons
    
    return dormant_ratio

def get_effective_rank(activations):

    feature_layer = activations[-1]
    # feature_layer = feature_layer - feature_layer.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(feature_layer)
    p = s / s.sum()
    effective_rank = torch.exp(- (p * torch.log(p + 1e-12)).sum())
    normalized_effective_rank = effective_rank / feature_layer.shape[0]
    return normalized_effective_rank.item()


def get_peturbations(env_name, num_level, perturb_range):
    env = gym.make(env_name,)
    observation = env.reset()[0]
    random_perturbations = [
        np.random.normal(0, perturb_range, observation.shape) for _ in range(num_level)
    ]
    # make the first random perturbation zero
    random_perturbations[0] = np.zeros(observation.shape)
    # Make the last perturbation zero
    # random_perturbations[-1] = np.zeros(observation.shape)
    return random_perturbations


if __name__ == '__main__':
    start_time = time.time()
    # - config setup
    parser = argparse.ArgumentParser()
    parser.add_argument('--env_name', type=str, default='CartPole-v1', help='environment ID, Acrobot-v1, CartPole-v1, LunarLander-v2')
    parser.add_argument('--obs_perturb_range', type=float, default=2, help='perturbation range')
    parser.add_argument('--level_num', type=int, default=3, help='number of levels')
    parser.add_argument('--level_switch', type=int, default=200, help='number of iterations per level_switch')
    parser.add_argument('--seed', type=int, default=0, help='Random generator seed')
    parser.add_argument('--gpu_no', type=str, default='0', help='gpu no.')
    parser.add_argument("--use_cluster", default=False, action='store_true')
    
    parser.add_argument('--alg', type=str, default='ppo', help='algorithm name')
    parser.add_argument('--opt', type=str, default='base', help='optimizer to use')
    parser.add_argument('--lr', type=float, default=0.001, help='learning rate')
    parser.add_argument('--scale_up_ratio', type=int, default=1, help='scale up ratio (via widening)')
    parser.add_argument('--act_f', type=str, default='l_relu', help='activation function')
    parser.add_argument('--batch_size', type=int, default=32, help='batch_size')
    parser.add_argument('--iteration_steps', type=int, default=800, help='interaction step num per iteration')
    parser.add_argument('--epoch', type=int, default=5, help='training epoch')
    parser.add_argument('--use_wandb', default=False, action='store_true', help='whether to use wandb for logging')
    parser.add_argument('--perturbation_index', type=int, default=0, help='index of the perturbation to use')
    parser.add_argument("--plasticity_metrics", default=False, action='store_true', help="whether to compute plasticity metrics (policy/value churn)")
    parser.add_argument('--l2_init_weight', type=float, default=0, help='weight for L2 regularization towards initial weights')
    parser.add_argument('--experiment_seed', type=int, default=0, help='seed for generating random perturbations and training experts')
    parser.add_argument("--csv_file_name", type=str, default="out_trac.csv", help="name of the output csv file for logging results")
    args = parser.parse_args()

    max_iterations = args.level_num * args.level_switch
    max_timesteps = 400
    state_scale = 1.0
    reward_scale = 20.0
    plasticity_flag = args.plasticity_metrics

        # - setup running env
    random.seed(args.seed)
    # np.random.seed(args.seed)
    np.random.seed(args.experiment_seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True

    random_perturbations = get_peturbations(args.env_name, args.level_num, args.obs_perturb_range)
    n = len(random_perturbations)
    all_possible_perturbations = list(itertools.permutations(range(n)))
    print(all_possible_perturbations)
    #Hardcoding some orderings 
    all_possible_perturbations = [(1,2,0), (2,1,0)]

    # Set device
    # print('- visible device:', os.environ["CUDA_VISIBLE_DEVICES"])
    print('- cuda available:', torch.cuda.is_available())
    if not args.use_cluster:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_no
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('- GPU/CPU device:', device)

    # - generate perturbation
    ordering = all_possible_perturbations[args.perturbation_index]
    random_perturbations = [random_perturbations[i] for i in ordering]
    # - set logger
    run_name = "->".join(map(str, ordering))
    if args.use_wandb:
        wandb.init(
            name=run_name,
            project='crl_ppo_control_aligned',
            config=vars(args),
            save_code=True,
            reinit=True,
        )
    print(f'- Using perturbation ordering: {ordering}')
    print(f'- Using perturbation: {random_perturbations}')
    # - setup env
    env = gym.make(args.env_name, render_mode="rgb_array")
    observation = env.reset()[0]
    n_actions = env.action_space.n
    feature_dim = observation.size

    # - init agent
    value_model = ValueNetwork(in_dim=feature_dim, activation=args.act_f,
                            scale_up_ratio=args.scale_up_ratio, device=device).to(device)
    policy_model = PolicyNetwork(in_dim=feature_dim, n=n_actions, activation=args.act_f,
                                scale_up_ratio=args.scale_up_ratio, device=device).to(device)

    # Store the initialized weights for L2-init
    value_model.value_weights_init = {name : param.detach().clone() for name, param in value_model.named_parameters()}
    policy_model.policy_weights_init = {name : param.detach().clone() for name, param in policy_model.named_parameters()}

    history_policy_list = [copy.deepcopy(policy_model)]
    history_value_list = [copy.deepcopy(value_model)]

    os.makedirs('trac_logs/', exist_ok=True)
    # - init alg
    if args.opt == "TRAC":
        trac_combined_optimizer = start_trac(log_file=f'trac_logs/{run_name}', Base=optim.Adam)(
            [
                {"params": policy_model.parameters(), "lr": args.lr},
                {"params": value_model.parameters(), "lr": args.lr},
            ]
        )
        combined_optimizer = trac_combined_optimizer
        print("USING TRAC.")
    elif args.opt == "base":
        base_combined_optimizer = torch.optim.Adam(
            [
                {"params": policy_model.parameters(), "lr": args.lr},
                {"params": value_model.parameters(), "lr": args.lr},
            ]
        )
        combined_optimizer = base_combined_optimizer
    else:
        print('- ERROR: Unknown optimizer.')
        raise NotImplementedError

    history = History()
    level = 0
    global_step_count = 0
    total_reward = 0
    value_activations_history, policy_activations_history = [], []
    feature_layer_policy_list, feature_layer_value_list = [], []
    value_hessian_rank_list, policy_hessian_rank_list = [] , [] 
    mean_reward_list = []
    environment_information_list = []

    for ite in range(max_iterations):
        # Switch perturbation level
        print("Iteration ", ite + 1, "/", max_iterations)
        if ite % args.level_switch == 0:
            random_perturbation = random_perturbations[level]
            level += 1

        environment_information_list.append(ordering[level-1])
        episodes_reward = []
        episodes_step = []
        ite_timestep = 0
        while ite_timestep < args.iteration_steps:
            observation = env.reset()[0]
            observation += random_perturbation
            episode = Episode()

            for timestep in range(max_timesteps):
                action, log_probability = policy_model.sample_action(observation / state_scale)
                value = value_model.state_value(observation / state_scale)

                new_observation, reward, done, _, _ = env.step(action)
                new_observation += random_perturbation

                episode.append(
                    observation=observation / state_scale,
                    action=action,
                    reward=reward,
                    value=value,
                    log_probability=log_probability,
                    reward_scale=reward_scale,
                )

                observation = new_observation
                global_step_count += 1
                ite_timestep += 1

                if done:
                    episode.end_episode(last_value=0)
                    break

                if timestep == max_timesteps - 1 or ite_timestep == args.iteration_steps:
                    value = value_model.state_value(observation / state_scale)
                    episode.end_episode(last_value=value)
                    break

            episodes_reward.append(reward_scale * np.sum(episode.rewards))
            history.add_episode(episode)
            episodes_step.append(timestep + 1)

        mean_rewards = np.mean(episodes_reward)
        mean_steps = np.mean(episodes_step)
        total_reward += mean_rewards

        mean_reward_list.append(mean_rewards)

        # NOTE - training stage
        history.build_dataset()
        data_loader = DataLoader(history, batch_size=args.batch_size, shuffle=True)
        ref_data_loader = DataLoader(history, batch_size=args.batch_size, shuffle=True)
        train_stats_dict, history_policy_list, history_value_list, value_activations, policy_activations, value_hessian_rank, policy_hessian_rank = \
            train_combined_networks_invest(policy_model, value_model, combined_optimizer,
                                        data_loader, ref_data_loader,
                                        history_policy_list, history_value_list,
                                        epochs=args.epoch, device=device, l2_init_weight=args.l2_init_weight)

        policy_activations_history.append(float(get_dormant_neurons_ratio(policy_activations)))
        value_activations_history.append(float(get_dormant_neurons_ratio(value_activations)))
        feature_layer_policy_list.append(float(get_effective_rank(policy_activations)))
        feature_layer_value_list.append(float(get_effective_rank(value_activations)))
        value_hessian_rank_list.append(float(value_hessian_rank))
        policy_hessian_rank_list.append(float(policy_hessian_rank))

        print(f'- Iteration num: {ite + 1}, Avg Return: {mean_rewards}, Avg Step: {mean_steps},'
            f" P Loss: {train_stats_dict['p_loss']:.2f}, V Loss: {train_stats_dict['v_loss']:.2f}")
        # wandb.log({'global_timestep': global_step_count,
        #            'itr_mean_return': mean_rewards, 'itr_mean_step': mean_steps}, step=ite + 1)
        # NOTE - log training stats
        if args.use_wandb:
            wandb.log({'global_timestep': global_step_count,
                    'itr_mean_return': mean_rewards, 'itr_mean_step': mean_steps,
                    'total_reward': total_reward,
                    'stats/policy_churn': train_stats_dict['policy_churn'],
                    'stats/value_churn': train_stats_dict['value_churn'],
                    'stats/policy_loss': train_stats_dict['p_loss'], 'stats/value_loss': train_stats_dict['v_loss']},
                    step=ite + 1)
        history.free_memory()
    
    #Check if file already exists 
    file_name = args.csv_file_name
    file_exists = os.path.isfile(file_name)
    with open(file_name, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['iteration', 'environment', 'seed','experiment_seed', 'order','mean_return', 'dormant_neurons_ratio_policy', 'dormant_neurons_ratio_value', 'effective_rank_policy', 'effective_rank_value', 'value_hessian_rank', 'policy_hessian_rank'])
        writer.writerows(zip(range(1, max_iterations + 1), environment_information_list, [args.seed] * max_iterations, [args.experiment_seed] * max_iterations, [run_name] * max_iterations, mean_reward_list, policy_activations_history, value_activations_history, feature_layer_policy_list, feature_layer_value_list, value_hessian_rank_list, policy_hessian_rank_list))

    eval_dict = {}
    for order in ordering: 
        r = evaluate_env(policy_model, env, random_perturbations[order], max_episodes=10, max_timesteps=400)
        eval_dict[order] = r
        file_exists = os.path.isfile("forgetting.csv")
    with open("forgetting.csv", "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['env_id', 'mean_return', 'seed', 'experiment_seed', 'order'])
        writer.writerows(zip(eval_dict.keys(), eval_dict.values(), [args.seed] * len(eval_dict), [args.experiment_seed] * len(eval_dict), [run_name] * len(eval_dict)))    


    print('========================================')
    print('Exp done.')
    print('Running time: ', time.time() - start_time)