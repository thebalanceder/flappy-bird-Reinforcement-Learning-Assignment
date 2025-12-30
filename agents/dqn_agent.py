import numpy as np
import os
import torch
from torch import nn
import torch.nn.functional as F


"""
Neural Network model structure for the DQN agent
"""
class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork, self).__init__()
        self.linear1 = nn.Linear(3, 128)
        # Output size 3 → actions: 0=free-fall, 1=single-jump, 2=double-jump
        self.linear2 = nn.Linear(128, 3)

    def forward(self, x):
        y = self.linear2(F.relu(self.linear1(x)))
        return y


"""
DQN agent for reinforcement learning
"""
class DQN_agent:
    def __init__(self, device):
        #Set up model
        self.device = device
        self.model = NeuralNetwork().to(device)

        #Set up experience buffer
        self.buffer = [[],[],[],[]]
        self.buffer_size = 10000

        #Training hyperparameters
        self.lr = 0.001
        self.batch_size = 64
        self.gamma = 0.2
        self.epsilon = 0.0

        #Set up training helpers
        self.loss_fn = nn.SmoothL1Loss()
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

    def act(self, state, train):
        state = torch.Tensor(state).to(self.device)

        #Choose action with max q value of if in training mode choose action according to epsilon greedy policy
        if np.random.rand() > self.epsilon or not train:
            with torch.no_grad():
                return self.model(state).data.max(0)[1].detach().cpu().item()
        else:
            return torch.randint(3,(1,))[0].item()

    def train(self):
        if len(self.buffer[0]) < self.batch_size:
            return 0.0

        # Trim buffer if too large
        if len(self.buffer[0]) > self.buffer_size:
            excess = len(self.buffer[0]) - self.buffer_size
            for i in range(4):
                del self.buffer[i][:excess]

        # Sample random batch
        indices = np.random.choice(len(self.buffer[0]), self.batch_size, replace=False)
        
        states = torch.tensor(self.buffer[0], dtype=torch.float32)[indices].to(self.device)
        next_states = torch.tensor(self.buffer[1], dtype=torch.float32)[indices].to(self.device)
        rewards = torch.tensor(self.buffer[2], dtype=torch.float32)[indices].to(self.device)
        actions = torch.tensor(self.buffer[3], dtype=torch.long)[indices].to(self.device).unsqueeze(1)

        # Q-values
        current_q = self.model(states).gather(1, actions)
        next_q = self.model(next_states).max(1)[0].detach()
        target_q = rewards + self.gamma * next_q

        # Loss
        loss = self.loss_fn(current_q, target_q.unsqueeze(1))

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.model.parameters(), 100)
        self.optimizer.step()

        return loss.item()

    def save(self, path):
        torch.save(self.model.state_dict(), path)

    def load(self, path):
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path))
            self.epsilon = 0.0  # greedy policy
            print(f"Model loaded from {path}")
