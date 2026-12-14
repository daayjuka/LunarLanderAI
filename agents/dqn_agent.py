import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class QNetwork(nn.Module):
    """Durum vektörünü alıp her eylem için Q değeri üreten küçük MLP."""

    def __init__(self, obs_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """Deneyimleri (s, a, r, s', done) önceden ayrılmış dizilerde saklar (dairesel tampon)."""

    def __init__(self, capacity, obs_dim, rng):
        self.capacity, self.rng = capacity, rng
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.pos, self.size = 0, 0

    def push(self, obs, action, reward, next_obs, done):
        i = self.pos
        self.obs[i], self.actions[i], self.rewards[i] = obs, action, reward
        self.next_obs[i], self.dones[i] = next_obs, done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(self.size, size=batch_size)
        return (self.obs[idx], self.actions[idx], self.rewards[idx],
                self.next_obs[idx], self.dones[idx])

    def __len__(self):
        return self.size


class DQNAgent:
    def __init__(self, observation_space, action_space, lr=5e-4, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995,
                 buffer_size=100_000, batch_size=64, learn_every=4, tau=1e-3,
                 hidden=128, seed=None):
        self.n_actions = action_space.n
        self.gamma, self.batch_size = gamma, batch_size
        self.learn_every, self.tau = learn_every, tau
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.rng = np.random.default_rng(seed)
        if seed is not None:
            torch.manual_seed(seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            # Ağ çok küçük: çok thread'in koordinasyon maliyeti hesaplamadan pahalı
            torch.set_num_threads(1)
        obs_dim = observation_space.shape[0]
        self.q_net = QNetwork(obs_dim, self.n_actions, hidden).to(self.device)
        self.target_net = QNetwork(obs_dim, self.n_actions, hidden).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr, foreach=True)
        self.memory = ReplayBuffer(buffer_size, obs_dim, self.rng)
        self.q_params = list(self.q_net.parameters())
        self.target_params = list(self.target_net.parameters())
        self.steps = 0

    def act(self, obs):
        if self.rng.random() < self.epsilon:                  # keşif
            return int(self.rng.integers(self.n_actions))
        with torch.no_grad():                                 # sömürü
            state = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.q_net(state).argmax(dim=1).item())

    def update(self, obs, action, reward, next_obs, terminated):
        self.memory.push(obs, action, reward, next_obs, terminated)
        self.steps += 1
        if self.steps % self.learn_every == 0 and len(self.memory) >= self.batch_size:
            self._learn()

    def _learn(self):
        obs, actions, rewards, next_obs, dones = (
            torch.as_tensor(x, device=self.device) for x in self.memory.sample(self.batch_size))

        # Hedef: r + γ · max_a' Q_hedef(s', a')  (bölüm bittiyse sadece r)
        with torch.no_grad():
            next_q = self.target_net(next_obs).max(dim=1).values
            target = rewards + self.gamma * next_q * (1.0 - dones)
        q = self.q_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        loss = F.smooth_l1_loss(q, target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_params, 10.0, foreach=True)
        self.optimizer.step()

        # Hedef ağı yavaşça ana ağa yaklaştır (soft update)
        with torch.no_grad():
            for t, q in zip(self.target_params, self.q_params):
                t.lerp_(q, self.tau)

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.q_net.state_dict(), path)

    def load(self, path):
        state = torch.load(path, map_location=self.device, weights_only=True)
        self.q_net.load_state_dict(state)
        self.target_net.load_state_dict(state)
