import os
import time
import numpy as np
import panda_gym  # type: ignore
import gymnasium as gym
from stable_baselines3 import SAC, PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor 

from wrappers import (
    MassRandomizationWrapper, 
    FrictionRandomizationWrapper, 
    SuccessHoldWrapper
)

def test_experiment(
    algo_class,
    model_path,
    env_type="target",
    episodes=50,
    render=False,
    vec_normalize_path=None,
    fixed_mass=None,
    fixed_friction=None,  
    hold_steps=0, 
    seed=None,
):
    
    render_mode = "human" if render else "rgb_array"
    
    env_kwargs = {
        "render_mode": render_mode,
        "type": env_type,
        "reward_type": "dense"
    }

    def wrap_env(env):
        if fixed_mass is not None:
            env = MassRandomizationWrapper(env, mode="fixed", default_mass=fixed_mass)
        if fixed_friction is not None:
            env = FrictionRandomizationWrapper(env, mode="fixed", default_friction=fixed_friction)
        if hold_steps > 0:
            env = SuccessHoldWrapper(env, hold_steps=hold_steps)
        return env

    def make_env():
        env = gym.make("PandaPush-v3", **env_kwargs)
        env = wrap_env(env)
        env = Monitor(env)
        return env

    env = DummyVecEnv([make_env])


    if vec_normalize_path and os.path.exists(vec_normalize_path):
        env = VecNormalize.load(vec_normalize_path, env)
        env.training = False
        env.norm_reward = False

    try:
        model = algo_class.load(model_path, env=env)
        if seed is not None:
            model.set_random_seed(seed)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    fps = 20
    sleep_time = 1.0 / fps
    episode_rewards = []
    episode_successes = []
    episode_lengths = []

    # zero_action = np.zeros((1,) + env.action_space.shape)
    
    for ep in range(episodes):
        obs = env.reset()
        done = False
        ep_reward = 0
        ep_success = False
        steps = 0
        
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done_array, info_array = env.step(action)
            ep_reward += reward[0]
            done = done_array[0]

            steps += 1
            
            if info_array[0].get("is_success", False):
                ep_success = True
                
            if render:
                time.sleep(sleep_time)
                
        episode_rewards.append(ep_reward)
        episode_successes.append(1.0 if ep_success else 0.0)
        episode_lengths.append(steps)
        
        if render:
            time.sleep(0.5)
            
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    success_rate = np.mean(episode_successes)
    mean_length = np.mean(episode_lengths)
    std_length = np.std(episode_lengths)
    
    print(f"Mean Episode Length: {mean_length:.2f} +/- {std_length:.2f}")
    print(f"Mean Reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"Success Rate: {success_rate:.2f}")

    env.close()

if __name__ == "__main__":

    test_experiment(
        algo_class=SAC,
        model_path="experiments/sac/sac_source/best_model",
        env_type="source",
        episodes=50,
        render=False,
        # fixed_mass=8.0,
        # fixed_friction=0.5,  
        # hold_steps=20,
        seed=42
    )

    # for mass in np.linspace(1.0, 10.0, 10):
    #     for friction in np.linspace(0.04, 0.8, 10):
    #         print("FRICTION = " + str(friction) + " | MASS = " + str(mass))
    #         test_experiment(
    #             algo_class=SAC,
    #             model_path="experiments/sac/sac_adr_new/final_model",
    #             env_type="target",
    #             episodes=50,
    #             render=False,
    #             fixed_mass=mass,
    #             fixed_friction=friction,  
    #             hold_steps=20,
    #             seed=42
    #         )

    pass