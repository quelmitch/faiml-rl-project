import gymnasium as gym
from base_wrapper import BaseADRWrapper

class MassRandomizationWrapper(BaseADRWrapper):
    def __init__(self, env, mass_range=(1.0, 5.0), default_mass=1.0, **kwargs):
        super().__init__(
            env, 
            param_name="mass", 
            param_range=mass_range, 
            default_val=default_mass, 
            **kwargs
        )

    def _apply_randomization(self, val):
        sim = self.env.unwrapped.task.sim
        object_body_id = sim._bodies_idx["object"]
        sim.physics_client.changeDynamics(
            bodyUniqueId=object_body_id,
            linkIndex=-1,
            mass=val,
        )


class FrictionRandomizationWrapper(BaseADRWrapper):
    def __init__(self, env, friction_range=(0.04, 1.20), default_friction=0.5, **kwargs):
        super().__init__(
            env, 
            param_name="friction", 
            param_range=friction_range, 
            default_val=default_friction, 
            **kwargs
        )

    def _apply_randomization(self, val):
        # Pybullet computes friction as: $\mu_{eff} = \mu_{object} \times \mu_{table}$
        # So: $\mu_{eff} = \mu_{object} \times 1.0 = \mu_{object}$
        sim = self.env.unwrapped.task.sim
        object_body_id = sim._bodies_idx["object"]
        table_body_id = sim._bodies_idx["table"]

        sim.physics_client.changeDynamics(
            bodyUniqueId=object_body_id,
            linkIndex=-1,
            lateralFriction=val,
        )
        
        sim.physics_client.changeDynamics(
            bodyUniqueId=table_body_id,
            linkIndex=-1,
            lateralFriction=1.0,
        ) 

class SuccessHoldWrapper(gym.Wrapper):
    def __init__(self, env, hold_steps=20):
        super().__init__(env)
        self.hold_steps = hold_steps
        self.current_hold = 0

    def reset(self, *, seed=None, options=None):
        self.current_hold = 0
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        
        
        is_success_raw = info.get("is_success", False)
        
        if is_success_raw:
            self.current_hold += 1
        else:
            self.current_hold = 0
            
        
        actual_success = bool(self.current_hold >= self.hold_steps)
        info["is_success"] = actual_success
        
        if terminated and not actual_success:
            terminated = False
            
        if actual_success:
            terminated = True
            
        return obs, reward, terminated, truncated, info