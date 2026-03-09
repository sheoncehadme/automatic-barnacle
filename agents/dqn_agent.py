import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

class TrickDQN(nn.Module):
    def __init__(self, state_dim=234, action_dim=6):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.fc(x)

class TrickDQNAgent:
    def __init__(self, state_dim, action_dim, lr=1e-4, gamma=0.99, buffer_size=10000, batch=64):
        self.q_net = TrickDQN(state_dim, action_dim)
        self.target_net = TrickDQN(state_dim, action_dim)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        
        self.memory = deque(maxlen=buffer_size)
        self.gamma = gamma
        self.epsilon = 1.0
        self.eps_min = 0.05
        self.eps_decay = 0.995
        self.batch_size = batch
        self.steps = 0

    def act(self, state, legal_mask=None):
        if random.random() < self.epsilon:
            return random.choice(legal_mask) if legal_mask is not None else random.randint(0,5)
        
        with torch.no_grad():
            q = self.q_net(torch.FloatTensor(state).unsqueeze(0))
            if legal_mask is not None:
                q[[i for i in range(6) if i not in legal_mask]] = -np.inf
            return q.argmax().item()

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def replay(self):
        if len(self.memory) < self.batch_size: return
        
        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor([t[0] for t in batch])
        actions = torch.LongTensor([t[1] for t in batch]).unsqueeze(1)
        rewards = torch.FloatTensor([t[2] for t in batch])
        next_states = torch.FloatTensor([t[3] for t in batch])
        dones = torch.BoolTensor([t[4] for t in batch])
        
        q = self.q_net(states).gather(1, actions).squeeze()
        next_q = self.target_net(next_states).max(1)[0].detach()
        target = rewards + self.gamma * next_q * (~dones)
        
        loss = nn.MSELoss()(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        self.steps += 1
        if self.steps % 1000 == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
        
        if self.epsilon > self.eps_min:
            self.epsilon *= self.eps_decay

    def save(self, path): torch.save(self.q_net.state_dict(), path)
    def load(self, path): self.q_net.load_state_dict(torch.load(path))