import gymnasium as gym
import numpy as np
from collections import deque

class BaseADRWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        param_name,
        param_range,
        default_val,
        mode="none",
        adr_queue_size=40,
        adr_threshold_min=0.40,
        adr_threshold_max=0.80,
        adr_delta=0.05,
        adr_boundary_sampling_p=0.2,
    ):
        super().__init__(env)
        
        self.param_name = param_name
        self.mode = mode
        self.val_min_limit, self.val_max_limit = param_range
        self.default_val = default_val

        self.adr_queue_size = adr_queue_size
        self.adr_threshold_min = adr_threshold_min
        self.adr_threshold_max = adr_threshold_max
        self.adr_delta = adr_delta
        self.adr_boundary_sampling_p = adr_boundary_sampling_p
        
        self.adr_min_buffer = deque(maxlen=adr_queue_size)
        self.adr_max_buffer = deque(maxlen=adr_queue_size)
        self.current_eval_min = None
        self.current_eval_max = None
        self.last_sample_type = None
        self.current_val = self.default_val

        if self.mode == "udr":
            self.val_min = self.val_min_limit 
            self.val_max = self.val_max_limit
        else: # "adr, "fixed", or "none" start at default
            self.val_min = self.default_val 
            self.val_max = self.default_val

    def _sample_param(self):
        if self.mode == "none":
            return None
        elif self.mode == "fixed":
            return self.default_val
        elif self.mode == "udr":
            return self.np_random.uniform(self.val_min, self.val_max)
        elif self.mode == "adr":
            # Forced Boundary Sampling
            if self.np_random.random() < self.adr_boundary_sampling_p:
                if self.np_random.random() < 0.5:
                    self.last_sample_type = "min_boundary"
                    return self.val_min
                else:
                    self.last_sample_type = "max_boundary"
                    return self.val_max
            # Uniform Sampling
            else:
                self.last_sample_type = "sampling"
                return self.np_random.uniform(self.val_min, self.val_max)
        else:
            raise NotImplementedError(f"Sampling strategy '{self.mode}' is not implemented.")
            
    def _update_adr_bounds(self):
        self.current_eval_min = None
        self.current_eval_max = None

        # Expand Lower Bound
        if len(self.adr_min_buffer) >= self.adr_queue_size:
            avg_success = np.mean(self.adr_min_buffer)
            self.current_eval_min = float(avg_success)

            if avg_success >= self.adr_threshold_max:
                self.val_min = max(self.val_min_limit, self.val_min - self.adr_delta)
            elif avg_success <= self.adr_threshold_min:
                self.val_min = min(self.default_val, self.val_min + self.adr_delta)

            self.adr_min_buffer.clear()

        # Expand Upper Bound
        if len(self.adr_max_buffer) >= self.adr_queue_size:
            avg_success = np.mean(self.adr_max_buffer)
            self.current_eval_max = float(avg_success)

            if avg_success >= self.adr_threshold_max:
                self.val_max = min(self.val_max_limit, self.val_max + self.adr_delta)
            elif avg_success <= self.adr_threshold_min:
                self.val_max = max(self.default_val, self.val_max - self.adr_delta)
                
            self.adr_max_buffer.clear()

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        
        new_val = self._sample_param()
        if new_val is not None:
            self.current_val = float(new_val)
            self._apply_randomization(self.current_val)
            
        obs = self._process_obs(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated

        if self.mode == "adr":
            if done:
                is_success = info.get("is_success", 0.0)
                if self.last_sample_type == "min_boundary":
                    self.adr_min_buffer.append(is_success)
                elif self.last_sample_type == "max_boundary":
                    self.adr_max_buffer.append(is_success)
                self._update_adr_bounds()

            info[f"adr_{self.param_name}_min"] = self.val_min
            info[f"adr_{self.param_name}_max"] = self.val_max
            
            if self.current_eval_min is not None:
                info[f"adr_{self.param_name}_success_min"] = self.current_eval_min
                self.current_eval_min = None
                
            if self.current_eval_max is not None:
                info[f"adr_{self.param_name}_success_max"] = self.current_eval_max
                self.current_eval_max = None
                
        obs = self._process_obs(obs)
        return obs, reward, terminated, truncated, info

    def _apply_randomization(self, val):
        pass

    def _process_obs(self, obs):
        return obs