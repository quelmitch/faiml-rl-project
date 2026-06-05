import os

from networks import Actor, Critic
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class ActorCritic:
    def __init__(self, 
            state_dim, action_dim,
            actor_kwargs=None,
            critic_kwargs=None,
            gamma = 0.99,
            actor_lr=1e-3,
            critic_lr=1e-3,
            device = DEVICE,
        ):
        self.device = device

        # Neural Networks
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.actor_kwargs = actor_kwargs if actor_kwargs is not None else {}
        self.actor = Actor(
            state_dim=self.state_dim, 
            action_dim=self.action_dim,
            **self.actor_kwargs
        ).to(self.device)

        self.critic_kwargs = critic_kwargs if critic_kwargs is not None else {}
        self.critic = Critic(
            state_dim,
            **self.critic_kwargs
        ).to(self.device)

        self.actor_lr = actor_lr
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), 
            lr=self.actor_lr,
        )

        self.critic_lr = critic_lr
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), 
            lr=self.critic_lr,
        )

        # Algorithm Parameters
        self.gamma = gamma

        # States & Counters
        self.ep_rewards = []
        self.latest_log_prob = 0
        self.episode_counter = 0
        self.best_reward = -float('inf')

    def select_action(self, state):
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)

        mu, sigma = self.actor(state_t)
        dist = torch.distributions.Normal(mu, sigma)
        prob = dist.sample()
        
        action = prob.detach().cpu().numpy()

        self.latest_log_prob = dist.log_prob(prob).sum()

        return action

    def store_reward(self, reward):
        self.ep_rewards.append(reward)
    
    def reset_episode(self):
        self.ep_rewards = []
        self.episode_counter += 1

    def update(self, state, reward, next_state, terminated):
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)
        next_state_t = torch.tensor(next_state, dtype=torch.float32, device=self.device)

        # Evaluate States
        v_current = self.critic(state_t)
        v_next = self.critic(next_state_t)

        td_target, td_error = self._get_one_step_td(reward, v_current, v_next, terminated)
        
        critic_loss = F.mse_loss(v_current.squeeze(), td_target.detach())
        actor_loss = -self.latest_log_prob * td_error.detach()
        
        # Step Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Step Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        return actor_loss.item(), critic_loss.item()

    def _get_one_step_td(self, reward, v_current, v_next, terminated):
        terminated_mask = 0.0 if terminated else 1.0
        td_target = reward + self.gamma*v_next * terminated_mask

        td_target = td_target.squeeze()
        v_current = v_current.squeeze()

        td_error = td_target - v_current

        return td_target, td_error
    
    def check_and_save(self, best_model_filename):
        ep_reward = sum(self.ep_rewards)
        if ep_reward > self.best_reward:
            self.best_reward = ep_reward
            self.save(best_model_filename)


    def save(self, filename="actor_critic.pth"):
        checkpoint = {
            # Hyperparams & Config
            'config': {
                'state_dim': self.state_dim,
                'action_dim': self.action_dim,
                'gamma': self.gamma,
                'actor_lr': self.actor_lr,
                'critic_lr': self.critic_lr,
                'actor_kwargs': self.actor_kwargs,
                'critic_kwargs': self.critic_kwargs
            },
            
            # Policy & Optimizers
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'actor_optimizer_state_dict': self.actor_optimizer.state_dict(),
            'critic_optimizer_state_dict': self.critic_optimizer.state_dict(),

            # State
            'episode_counter': self.episode_counter,
            'best_reward': self.best_reward,
        }

        torch.save(checkpoint, filename)
        # print(f"Model saved to {filename}")

    @classmethod
    def load(cls, filename="actor_critic.pth", device=DEVICE):
        if not os.path.isfile(filename):
            raise FileNotFoundError(f"No model found at {filename}")
        
        checkpoint = torch.load(filename, map_location=device, weights_only=False)
        config = checkpoint.get('config')

        agent = cls(
            state_dim=config['state_dim'],
            action_dim=config['action_dim'],
            actor_kwargs=config.get('actor_kwargs', {}),
            critic_kwargs=config.get('critic_kwargs', {}),
            gamma=config.get('gamma', 0.99),
            actor_lr=config.get('actor_lr', 1e-3),
            critic_lr=config.get('critic_lr', 1e-3),
            device=device,
        )

        agent.actor.load_state_dict(checkpoint['actor_state_dict'])
        agent.critic.load_state_dict(checkpoint['critic_state_dict'])
        agent.actor_optimizer.load_state_dict(checkpoint['actor_optimizer_state_dict'])
        agent.critic_optimizer.load_state_dict(checkpoint['critic_optimizer_state_dict'])
        agent.episode_counter = checkpoint['episode_counter']
        agent.best_reward = checkpoint.get('best_reward', -float('inf'))
        
        print(f"Model successfully loaded from {filename}")
        
        return agent
    
    def __str__(self):
        actor_str = str(self.actor).replace('\n', '\n    ')
        critic_str = str(self.critic).replace('\n', '\n    ')

        return (
            f"Actor-Critic Agent Config:\n"
            f"  State Dim:         {self.state_dim}\n"
            f"  Action Dim:        {self.action_dim}\n"
            f"  Gamma:             {self.gamma}\n"
            f"  Actor LR:          {self.actor_lr}\n"
            f"  Critic LR:         {self.critic_lr}\n"
            f"  Device:            {self.device}\n"
            f"    {actor_str}\n"
            f"    {critic_str}\n"
        )