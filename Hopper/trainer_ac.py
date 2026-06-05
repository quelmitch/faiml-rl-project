import random
import time

import numpy as np
import torch
import utils as u
from actor_critic import ActorCritic

def train(agent, env, num_episodes, window_size = 50, paths=None, seed=None):
    history = []
    window_rewards = []
    window_steps = []

    start_time = time.time()
    for ep in range(num_episodes):
        state, _ = env.reset(seed=seed)
        done = False

        ep_actor_losses = []
        ep_critic_losses = []
        
        while not done:
            action = agent.select_action(state)
            clipped_action = np.clip(action, env.action_space.low, env.action_space.high)

            next_state, reward, terminated, truncated, _ = env.step(clipped_action)
            done = terminated or truncated

            agent.store_reward(reward)

            a_loss, c_loss = agent.update(state, reward, next_state, terminated)
            ep_actor_losses.append(a_loss)
            ep_critic_losses.append(c_loss)
            
            state = next_state

        ep_reward = sum(agent.ep_rewards)
        ep_len = len(agent.ep_rewards)
        avg_a_loss = np.mean(ep_actor_losses) if ep_actor_losses else 0
        avg_c_loss = np.mean(ep_critic_losses) if ep_critic_losses else 0
        
        agent.check_and_save(paths["best_model"])
        agent.reset_episode()

        time_elapsed = time.time() - start_time

        history.append({
            "episode": ep,
            "reward": ep_reward,
            "steps": ep_len,
            "actor_loss": avg_a_loss,
            "critic_loss": avg_c_loss,
            "time_sec": time_elapsed
        }) 

        window_rewards.append(ep_reward)
        window_steps.append(ep_len)
    
        if ep % window_size == 0 and ep > 0:
            u.log_rollout(ep, window_rewards, window_steps, window_size)
            window_rewards, window_steps = [], []


    u.save_training_logs(history, paths["csv"])

def run_experiment(exp_name, actor_lr=3e-4, critic_lr=1e-3, init_sigma=0.5, forward_weight=1.0, num_episodes=1500, hidden_dim=64, seed=42):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            
    paths = u.setup_experiment("actor_critic", exp_name)
        
    env = u.make_hopper_env(forward_weight=forward_weight)
    if seed is not None:
        env.action_space.seed(seed)
    
    agent = ActorCritic(
        state_dim=env.observation_space.shape[0], 
        action_dim=env.action_space.shape[0],
        actor_kwargs={"init_sigma": init_sigma, "hidden_dim": hidden_dim},
        critic_kwargs={"hidden_dim": hidden_dim},
        gamma=0.99,
        actor_lr=actor_lr,
        critic_lr=critic_lr,
        device='cuda' if torch.cuda.is_available() else 'cpu',
    )

    print(f"\nStarting: {exp_name} | Folder: {paths['folder']}")
    print(agent)

    train(agent, env, num_episodes, paths=paths)
    
    agent.save(paths["final_model"])
    env.close()

if __name__ == '__main__':
    run_experiment("AC1", actor_lr=1e-4, critic_lr=1e-3, forward_weight=3.0, num_episodes=5000)

    print()
    
