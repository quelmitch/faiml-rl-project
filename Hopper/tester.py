import random

import gymnasium as gym
import numpy as np
import torch
from reinforce import REINFORCE
from actor_critic import ActorCritic

def test(agent, seed=None):
    while True:
        state, _ = env.reset(seed=seed)
        done = False
        
        while not done:
            action = agent.select_action(state)
            clipped_action = np.clip(action, env.action_space.low, env.action_space.high)
            
            next_state, reward, terminated, truncated, _ = env.step(clipped_action)
            done = terminated or truncated
                                    
            state = next_state

if __name__ == '__main__':
    seed = 42

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        
    env = gym.make('Hopper-v4', render_mode='human')
 
    # agent = REINFORCE.load("experiments/reinforce/01_Hard_Baseline/model_best.pth")
    agent = ActorCritic.load("experiments/actor_critic/01_Baseline/model_best.pth")

    test(agent)

    env.close()
