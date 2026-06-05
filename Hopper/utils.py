import os

import gymnasium as gym
import numpy as np
import pandas as pd

def make_hopper_env(forward_weight=1.0, ctrl_cost_weight=1e-3, healthy_reward=1.0):
    return gym.make(
        'Hopper-v4', 
        forward_reward_weight=forward_weight, 
        ctrl_cost_weight=ctrl_cost_weight, 
        healthy_reward=healthy_reward
    )

def save_training_logs(history, save_path):
    df = pd.DataFrame(history)
    df.to_csv(save_path, index=False)
    print(f"\nTraining complete. Logs saved to {save_path}")


def setup_experiment(algo_name, exp_name):
    folder_path = os.path.join(f"experiments/{algo_name}", exp_name)
    os.makedirs(folder_path, exist_ok=True)
    
    paths = {
        "folder": folder_path,
        "csv": os.path.join(folder_path, "log.csv"),
        "best_model": os.path.join(folder_path, "model_best.pth"),
        "final_model": os.path.join(folder_path, "model_final.pth")
    }
    return paths


def log_rollout(ep, window_rewards, window_steps, window_size):
    avg_reward = int(np.mean(window_rewards))
    avg_steps = int(np.mean(window_steps))

    print(f"Ep: {ep:4d} | Avg Window Steps ({window_size}): {avg_steps} | Avg Window Reward ({window_size}): {avg_reward:6.2f}")