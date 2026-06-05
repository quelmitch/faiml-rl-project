import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=64, num_hidden_layers=2, init_sigma=0.5):
        super().__init__()

        layers = []

        # Input Layer
        layers.append(nn.Linear(state_dim, hidden_dim))
        layers.append(nn.Tanh())

        # Hidden Layers
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        self.network = nn.Sequential(*layers)

        # Output Layer
        self.mu_head = nn.Linear(hidden_dim, action_dim)

        # Standard Deviation as Independente Learnable Parameter
        # preliminary tested also with:
        # - constant value (0.5): the agent learns but never stabilizes in the long term (should add decay schedule)
        # - second network head: totally unstable
        self.init_sigma = init_sigma
        init_value = math.log(math.exp(init_sigma) - 1) # softplus(x) = ln(1 + e^x) , inverse_softplus(y) = ln(e^y - 1)
        self.sigma = torch.nn.Parameter(torch.zeros(action_dim) + init_value)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, state):
        x = self.network(state)
        mu = self.mu_head(x)
        sigma = F.softplus(self.sigma) + 1e-5
        
        return mu, sigma
    
    def __str__(self):
        return f"Actor Network (init_sigma={self.init_sigma}):\n{super().__str__()}"

class Critic(nn.Module):
    def __init__(self, state_dim=11, hidden_dim=64, num_hidden_layers=2,):
        super().__init__()

        layers = []

        # Input Layer
        layers.append(nn.Linear(state_dim, hidden_dim))
        layers.append(nn.Tanh())

        # Hidden Layers
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        self.network = nn.Sequential(*layers)

        # Output Layer
        self.value_head = nn.Linear(hidden_dim, 1)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_normal_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, state):
        x = self.network(state)
        value = self.value_head(x)
        return value
    
    def __str__(self):
        return f"Critic Network:\n{super().__str__()}"