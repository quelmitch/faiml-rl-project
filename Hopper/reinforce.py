import os
from networks import Actor
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class REINFORCE:              
    def __init__(self, 
        state_dim, action_dim,
        actor_kwargs=None,
        gamma = 0.99,
        hard_baseline = 0,
        lr=1e-3,
        normalize_returns=False,
        device = DEVICE,
    ):
        self.device = device

        # Neural Network
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.actor_kwargs = actor_kwargs if actor_kwargs is not None else {}
        self.policy = Actor(
            state_dim=self.state_dim, 
            action_dim=self.action_dim,
            **self.actor_kwargs
        ).to(self.device)

        self.lr = lr
        self.policy_optimizer = torch.optim.Adam(
            self.policy.parameters(), 
            lr=lr,
        )

        # REINFORCE Parameters
        self.gamma = gamma
        self.hard_baseline = hard_baseline
        self.normalize_returns = normalize_returns

        # States & Counters
        self.ep_rewards = []
        self.ep_log_probs = []
        self.episode_counter = 0
        self.best_ep_reward = -float('inf')

    def select_action(self, state):
        state_t = torch.tensor(state, dtype=torch.float32, device=self.device)

        mu, sigma = self.policy(state_t)
        dist = torch.distributions.Normal(mu, sigma)
        prob = dist.sample()
        
        action = prob.detach().cpu().numpy()

        self.ep_log_probs.append(dist.log_prob(prob).sum())

        return action
    
    def store_reward(self, reward):
        self.ep_rewards.append(reward)

    def update(self, best_model_filename="reinforce_best.pth"):
        self.episode_counter += 1
        
        loss = self._get_loss()
        
        self.policy_optimizer.zero_grad()
        loss.backward()
        self.policy_optimizer.step()

        ep_reward = sum(self.ep_rewards)
        if ep_reward > self.best_ep_reward:
            self.best_ep_reward = ep_reward
            self.save(best_model_filename)

        self.ep_log_probs = []
        self.ep_rewards = []

        return loss.item()

    def _get_discounted_returns(self):
        discounted_returns = []
        R = 0
        
        # Returns-to-go
        for r in self.ep_rewards[::-1]:
            R = r + self.gamma * R
            discounted_returns.insert(0, R)
            
        discounted_returns = torch.tensor(discounted_returns, dtype=torch.float32).to(self.device)

        # Baseline: Normalize Returns
        if self.normalize_returns and len(discounted_returns) > 1:
            discounted_returns = (discounted_returns - discounted_returns.mean()) / (discounted_returns.std() + 1e-8)

        return discounted_returns
           
    def _get_loss(self):
        discounted_returns = self._get_discounted_returns()

        log_probs_tensor = torch.stack(self.ep_log_probs)

        loss = -(log_probs_tensor * (discounted_returns - self.hard_baseline)).mean()

        return loss

    def save(self, filename="reinforce.pth"):
            checkpoint = {
                # Hyperparams & Config
                'config': {
                    'state_dim': self.state_dim,
                    'action_dim': self.action_dim,
                    'gamma': self.gamma,
                    'lr': self.lr,
                    'hard_baseline': self.hard_baseline,
                    'normalize_returns': self.normalize_returns,
                    'actor_kwargs': self.actor_kwargs
                },
                
                # Policy & Optimizer
                'policy_state_dict': self.policy.state_dict(),
                'optimizer_state_dict': self.policy_optimizer.state_dict(),

                # State
                'episode_counter': self.episode_counter,
                'best_reward': self.best_ep_reward,
            }

            torch.save(checkpoint, filename)
            print(f"Model saved to {filename}")

    @classmethod
    def load(cls, filename="reinforce.pth", device=DEVICE):
        if not os.path.isfile(filename):
            raise FileNotFoundError(f"No model found at {filename}")
        
        checkpoint = torch.load(filename, map_location=device, weights_only=False)
        config = checkpoint.get('config')

        agent = cls(
            state_dim=config['state_dim'],
            action_dim=config['action_dim'],
            actor_kwargs=config['actor_kwargs'],
            gamma=config.get('gamma', 0.99),
            hard_baseline=config.get('hard_baseline', 0),
            lr=config.get('lr', 1e-3),
            normalize_returns=config.get('normalize_returns', False),
            device=device,
        )

        agent.policy.load_state_dict(checkpoint['policy_state_dict'])
        agent.policy_optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        agent.episode_counter = checkpoint['episode_counter']
        agent.best_ep_reward = checkpoint.get('best_reward', -float('inf'))
        
        print(f"Model successfully loaded from {filename}")
        
        return agent

    def __str__(self):
        policy_str = str(self.policy).replace('\n', '\n    ')

        return (
            f"REINFORCE Agent Config:\n"
            f"  State Dim:         {self.state_dim}\n"
            f"  Action Dim:        {self.action_dim}\n"
            f"  Gamma:             {self.gamma}\n"
            f"  Learning Rate:     {self.lr}\n"
            f"  Hard Baseline:     {self.hard_baseline}\n"
            f"  Normalize Returns: {self.normalize_returns}\n"
            f"  Device:            {self.device}\n"
            f"  {policy_str}\n"
        )