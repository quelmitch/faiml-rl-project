import random
import time

import numpy as np
import torch
import utils as u
from reinforce import REINFORCE

def train(agent, env, num_episodes, window_size = 50, paths=None, seed=None):
    history = []
    window_rewards = []
    window_steps = []

    start_time = time.time()
    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed)
        done = False
        
        while not done:
            action = agent.select_action(state)
            clipped_action = np.clip(action, env.action_space.low, env.action_space.high)
            
            next_state, reward, terminated, truncated, _ = env.step(clipped_action)
            done = terminated or truncated

            agent.store_reward(reward)
            
            state = next_state

        ep_reward = sum(agent.ep_rewards)
        ep_len = len(agent.ep_rewards)
        
        ep_loss = agent.update(best_model_filename=paths["best_model"])

        time_elapsed = time.time() - start_time

        history.append({
            "episode": ep,
            "reward": ep_reward,
            "steps": ep_len,
            "loss": ep_loss,
            "time_sec": time_elapsed
        })  

        window_rewards.append(ep_reward)
        window_steps.append(ep_len)
    
        if ep % window_size == 0 and ep > 0:
            u.log_rollout(ep, window_rewards, window_steps, window_size)
            window_rewards, window_steps = [], []

    u.save_training_logs(history, paths["csv"])

def run_experiment(exp_name, lr=3e-4, normalize_returns=False, init_sigma=0.5, hard_baseline=0, forward_weight=1.0, num_episodes=1500, hidden_dim=64, seed=42):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            
    paths = u.setup_experiment("reinforce", exp_name)

    env = u.make_hopper_env(forward_weight=forward_weight)
    if seed is not None:
        env.action_space.seed(seed)
    
    agent = REINFORCE(
        state_dim=env.observation_space.shape[0], 
        action_dim=env.action_space.shape[0],
        actor_kwargs={"init_sigma": init_sigma, "hidden_dim": hidden_dim},
        gamma=0.99,
        lr=lr,
        hard_baseline=hard_baseline,
        normalize_returns=normalize_returns,
        device='cuda',
    )

    print(f"\nStarting: {exp_name} | Folder: {paths['folder']}")
    print(agent)
    
    train(agent, env, num_episodes, paths=paths)
    
    agent.save(paths["final_model"])
    env.close()

if __name__ == '__main__':
    # run_experiment("Baseline_0", lr=3e-4, hard_baseline=0, init_sigma=0.5, forward_weight=3.0, num_episodes=5000)
    run_experiment("Baseline_20", lr=3e-4, hard_baseline=20, init_sigma=0.5, forward_weight=3.0, num_episodes=5000)
    # run_experiment("Baseline_200", lr=3e-4, hard_baseline=200, init_sigma=0.5, forward_weight=3.0, num_episodes=5000)









    # run_experiment("02_Norm_False", lr=3e-4, normalize_returns=False, init_sigma=0.5)
    # run_experiment("03_Norm_True",  lr=3e-4, normalize_returns=True,  init_sigma=0.5)

    # run_experiment("04_Reward_Fwd3x", lr=3e-4, hard_baseline=20, init_sigma=0.5, forward_weight=3.0)

    # run_experiment("05_LR_1e-3", lr=1e-3, hard_baseline=20, init_sigma=0.5, forward_weight=3.0)
    # run_experiment("06_LR_5e-5", lr=5e-5, hard_baseline=20, init_sigma=0.5, forward_weight=3.0)
    
    # run_experiment("07_Sigma_0.7", lr=3e-4, hard_baseline=20, init_sigma=0.7, forward_weight=3.0)
    # run_experiment("08_Sigma_0.2", lr=3e-4, hard_baseline=20, init_sigma=0.2, forward_weight=3.0)

    # run_experiment("09", lr=3e-4, hard_baseline=20, forward_weight=3.0, hidden_dim=64, num_episodes=5000)

    print()
    
