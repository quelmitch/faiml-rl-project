# tensorboard --logdir ./experiments/sac/01/tensorboard

import os
import gymnasium as gym
import panda_gym # type: ignore
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor

from wrappers import (
    MassRandomizationWrapper, 
    FrictionRandomizationWrapper, 
    SuccessHoldWrapper
)

class SaveBestReplayBufferCallback(BaseCallback):
    def __init__(self, save_path: str):
        super().__init__()
        self.save_path = save_path

    def _init_callback(self) -> None:
        os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        buffer_file_path = os.path.join(self.save_path, "best_replay_buffer")
        self.model.save_replay_buffer(buffer_file_path)
        return True

class ADRLogCallback(BaseCallback):
    def __init__(self):
        super().__init__()

    def _on_step(self) -> bool:
        if "infos" in self.locals:
            infos = self.locals["infos"]
            if len(infos) > 0:
                info = infos[0] # Take CPU 0 env info
                
                # Log Mass ADR Metrics
                if "adr_mass_min" in info: self.logger.record("adr/mass_min", info["adr_mass_min"])
                if "adr_mass_max" in info: self.logger.record("adr/mass_max", info["adr_mass_max"])
                if "adr_mass_success_min" in info: self.logger.record("adr/mass_success_min", info["adr_mass_success_min"])
                if "adr_mass_success_max" in info: self.logger.record("adr/mass_success_max", info["adr_mass_success_max"])

                # Log Friction ADR Metrics
                if "adr_friction_min" in info: self.logger.record("adr/friction_min", info["adr_friction_min"])
                if "adr_friction_max" in info: self.logger.record("adr/friction_max", info["adr_friction_max"])
                if "adr_friction_success_min" in info: self.logger.record("adr/friction_success_min", info["adr_friction_success_min"])
                if "adr_friction_success_max" in info: self.logger.record("adr/friction_success_max", info["adr_friction_success_max"])
                    
        return True

def run_experiment(
    exp_name, 
    env_type="source", 
    timesteps=1_000_000, 
    lr=3e-4, 
    learning_starts=10_000,
    gradient_steps=1,
    batch_size=256, 
    gamma=0.99,
    ent_coef="auto",
    max_episode_steps=100,
    policy_kwargs=None,
    wrap_kwargs=None, 
    load=None,
    seed=None,
):
    folder_path = os.path.join("experiments", "sac", exp_name)
    os.makedirs(folder_path, exist_ok=True)
    tensorboard_path = os.path.join(folder_path, "tensorboard")

    env_kwargs = {
        "type": env_type,
        "reward_type": "dense", 
        "max_episode_steps": max_episode_steps
    }
    
    wrap_kwargs = wrap_kwargs or {}

    def make_env():
        env = gym.make("PandaPush-v3", **env_kwargs)
        
        if "hold_steps" in wrap_kwargs and wrap_kwargs["hold_steps"] > 0:
            env = SuccessHoldWrapper(env, hold_steps=wrap_kwargs["hold_steps"])
        if "mass" in wrap_kwargs:
            env = MassRandomizationWrapper(env, **wrap_kwargs["mass"])
        if "friction" in wrap_kwargs:
            env = FrictionRandomizationWrapper(env, **wrap_kwargs["friction"])
            
        env = Monitor(env)
                    
        return env

    train_env = DummyVecEnv([make_env])
    eval_env = DummyVecEnv([make_env])

    best_buffer_callback = SaveBestReplayBufferCallback(save_path=folder_path)
    
    eval_freq = max(timesteps // 30, 1)
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=folder_path,
        log_path=folder_path,
        eval_freq=eval_freq,
        n_eval_episodes=50,
        deterministic=True, 
        render=False,
        callback_on_new_best=best_buffer_callback, 
    )

    adr_logger = ADRLogCallback()

    if load:        
        model_load_path = os.path.join(folder_path, f"{load}_model.zip")
        buffer_load_path = os.path.join(folder_path, f"{load}_replay_buffer.pkl")

        if not os.path.exists(model_load_path):
            print(f"Model path '{model_load_path}' not found.")
            return
        
        if not os.path.exists(buffer_load_path):
            print(f"Replay buffer path '{buffer_load_path}' not found.")
            return
        
        print(f"Loading model: {model_load_path}")
        model = SAC.load(
            model_load_path,
            env=train_env, 
            tensorboard_log=tensorboard_path,
            device="cuda",
        )
        if seed is not None:
            model.set_random_seed(seed)

        model.load_replay_buffer(buffer_load_path)
        reset_timesteps = False
    else:
        model = SAC(
            policy='MultiInputPolicy', 
            policy_kwargs=policy_kwargs,
            learning_rate=lr,
            batch_size=batch_size,
            ent_coef=ent_coef,
            gamma=gamma,
            learning_starts=learning_starts,
            gradient_steps=gradient_steps,
            env=train_env, 
            verbose=1, 
            tensorboard_log=tensorboard_path, 
            device="cuda",
            seed=seed,
        )
        reset_timesteps = True

    model.learn(
        total_timesteps=timesteps,
        callback=[eval_callback, adr_logger],
        progress_bar=True,
        reset_num_timesteps=reset_timesteps
    )

    model.save(os.path.join(folder_path, "final_model.zip"))
    model.save_replay_buffer(os.path.join(folder_path, "final_replay_buffer"))

    train_env.close()
    eval_env.close()

if __name__ == "__main__":
    # https://github.com/qgallouedec/panda-gym/issues/53


    # source_kwargs = {
    #     "mass": {
    #         "mode": "fixed",
    #         "default_mass": 1.0,
    #     },
    #     "hold_steps": 20
    # }
    # run_experiment(
    #     "sac_source_new", 
    #     env_type="source",
    #     timesteps=1_000_000, 
    #     learning_starts=100_000, 
    #     gradient_steps=-1, 
    #     max_episode_steps=100,
    #     wrap_kwargs=source_kwargs,
    #     seed=42,
    # )

    target_kwargs = {
        "mass": {
            "mode": "fixed",
            "default_mass": 8.0,
        },
        "friction": {
            "mode": "fixed",
            "default_friction": 0.5,
        },
        "hold_steps": 20
    }
    run_experiment(
        "sac_target_new", 
        env_type="target",
        timesteps=1_000_000, 
        learning_starts=100_000, 
        gradient_steps=-1, 
        max_episode_steps=100,
        wrap_kwargs=target_kwargs,
        seed=42,
    )


    # udr_kwargs = {
    #     "mass": {
    #         "mode": "udr",
    #         "mass_range": (0.2, 10.0),
    #     },
    #     "friction": {
    #         "mode": "udr",
    #         "friction_range": (0.04, 0.80),
    #     },
    #     "hold_steps": 20
    # }
    # run_experiment(
    #     "sac_udr_new", 
    #     env_type="source", 
    #     timesteps=1_000_000, 
    #     learning_starts=100_000, 
    #     gradient_steps=-1, 
    #     max_episode_steps=100, 
    #     wrap_kwargs=udr_kwargs,
    #     seed=42,
    # )

    # adr_kwargs = {
    #     "mass": {
    #         "mode": "adr",
    #         "mass_range": (0.2, 10.0), 
    #         "default_mass": 1.0,
    #         "adr_queue_size": 30,
    #         "adr_threshold_max": 0.80,
    #         "adr_threshold_min": 0.40,
    #         "adr_delta": 0.25,
    #         "adr_boundary_sampling_p": 0.30
    #     },
    #     "friction": {
    #         "mode": "adr",
    #         "friction_range": (0.04, 0.80), 
    #         "default_friction": 0.5,
    #         "adr_queue_size": 30, 
    #         "adr_threshold_max": 0.80, 
    #         "adr_threshold_min": 0.40, 
    #         "adr_delta": 0.02,
    #         "adr_boundary_sampling_p": 0.30 
    #     },
    #     "hold_steps": 20
    # }

    # run_experiment(
    #     "sac_adr_new", 
    #     env_type="source", 
    #     timesteps=1_000_000, 
    #     learning_starts=100_000, 
    #     gradient_steps=-1, 
    #     max_episode_steps=100, 
    #     wrap_kwargs=adr_kwargs,
    #     seed=42,
    # )


    # OLD CODE EXPERIMENTS

    # run_experiment(
    #     "sac_source", 
    #     env_type="source", 
    #     num_cpu=1, 
    #     timesteps=1_000_000, 
    #     learning_starts=100_000, 
    #     gradient_steps=-1, 
    #     max_episode_steps=100,
    #     seed=42,
    # )

    # run_experiment(
    #     "sac_target", 
    #     env_type="target", 
    #     num_cpu=1, 
    #     timesteps=1_000_000, 
    #     learning_starts=100_000, 
    #     gradient_steps=-1, 
    #     max_episode_steps=100,
    #     seed=42,
    # )

    # udr_kwargs = {
    #     "mode": "udr",
    #     "mass_range": (1.0, 20.0)
    # }
    # run_experiment(
    #     "sac_udr_extended", 
    #     env_type="source", 
    #     num_cpu=1, 
    #     timesteps=1_000_000, 
    #     learning_starts=100_000, 
    #     gradient_steps=-1, 
    #     max_episode_steps=100,
    #     wrapper_class=RandomizationWrapper,
    #     wrapper_kwargs=udr_kwargs,
    #     seed=42,
    # )

    # adr_kwargs = {
    #     "mode": "adr",
    #     "mass_range": (0.1, 10.0),
    #     "adr_queue_size": 40,
    #     "adr_threshold_max": 0.80,
    #     "adr_threshold_min": 0.40,
    #     "adr_delta": 0.1,
    #     "adr_boundary_sampling_p": 0.2
    # }
    # run_experiment(
    #     "sac_adr", 
    #     env_type="source", 
    #     num_cpu=1, 
    #     timesteps=1_000_000, 
    #     learning_starts=100_000, 
    #     gradient_steps=-1, 
    #     max_episode_steps=100,
    #     wrapper_class=RandomizationWrapper,
    #     wrapper_kwargs=adr_kwargs,
    #     seed=42,
    # )

    pass