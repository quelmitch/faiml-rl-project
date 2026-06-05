import os
import panda_gym # type: ignore
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize
from stable_baselines3.common.env_util import make_vec_env

class SaveVecNormalizeCallback(BaseCallback):
    # https://github.com/DLR-RM/stable-baselines3/issues/468
    def __init__(self, save_path: str, verbose=0):
        super().__init__(verbose)
        self.save_path = save_path

    def _init_callback(self) -> None:
        os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if isinstance(self.training_env, VecNormalize):
            self.training_env.save(os.path.join(self.save_path, "vec_normalize.pkl"))
        return True

def run_experiment(
    exp_name, 
    env_type="source", 
    timesteps=1_000_000, 
    learning_rate=3e-4, 
    ent_coef=0,
    batch_size=64, 
    n_steps=2048,
    policy_kwargs=None,
    num_cpu=16,
    seed=None,
):
    folder_path = os.path.join("experiments", "ppo", exp_name)
    os.makedirs(folder_path, exist_ok=True)
    tensorboard_path = os.path.join(folder_path, "tensorboard")

    env_kwargs = {
        "type": env_type,
        "reward_type": "dense"
    }

    train_env = make_vec_env("PandaPush-v3", n_envs=num_cpu, seed=seed, vec_env_cls=SubprocVecEnv, env_kwargs=env_kwargs)
    train_env = VecNormalize(train_env, norm_obs=True, norm_reward=True)

    eval_env = make_vec_env("PandaPush-v3", n_envs=1, seed=seed, vec_env_cls=DummyVecEnv, env_kwargs=env_kwargs)
    eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, training=False)
    
    save_vec_normalize = SaveVecNormalizeCallback(save_path=folder_path)
    
    eval_freq = max((timesteps // 20) // num_cpu, 1)
    eval_callback = EvalCallback(
        eval_env, 
        best_model_save_path=folder_path,
        log_path=folder_path,
        eval_freq=eval_freq,
        n_eval_episodes=50,
        deterministic=True, 
        render=False,
        callback_on_new_best=save_vec_normalize
    )

    model = PPO(
        policy='MultiInputPolicy', 
        policy_kwargs=policy_kwargs,

        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        ent_coef=ent_coef,

        env=train_env, 
        verbose=1, 
        tensorboard_log=tensorboard_path, 
        device="cuda",
        seed=seed,
    )

    model.learn(total_timesteps=timesteps, callback=eval_callback, progress_bar=True)

    model.save(os.path.join(folder_path, "final_model.zip"))
    train_env.save(os.path.join(folder_path, "final_vec_normalize.pkl"))
    
    train_env.close()
    eval_env.close()

if __name__ == "__main__":    
    run_experiment(
        "01_Baseline", 
        env_type="source", 
        num_cpu=10, 
        timesteps=3_000_000, 
        ent_coef=0.01, 
        batch_size=256, 
        seed=42
    )