import gymnasium as gym
import numpy as np
import os

LOWS  = np.array([-0.6, -0.1, -1.0, -1.5, -0.6, -1.0])
HIGHS = np.array([ 0.6,  1.4,  1.0,  0.5,  0.6,  1.0])
BINS  = (4, 4, 5, 5, 5, 5)

class RandomAgent:
    #AJAN RASTGELE HARETEK EDER

    def __init__(self, action_space: gym.Space, seed: int | None = None):
        self.action_space = action_space
        self.action_space.seed(seed)

    def act(self, observation):
        return self.action_space.sample()

class QLearningAgent:
    def __init__(self, action_space, bins=BINS, alpha=0.05, gamma=0.99,
                 epsilon=1.0, epsilon_min=0.05, epsilon_decay=0.9997, seed=None):
        self.n_actions = action_space.n
        self.alpha, self.gamma = alpha, gamma  # alpha: öğrenme oranının alt sınırı
        self.epsilon, self.epsilon_min, self.epsilon_decay = epsilon, epsilon_min, epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.bins = np.array(bins)
        shape = tuple(bins) + (2, 2, self.n_actions)
        self.q = np.zeros(shape)
        self.visits = np.zeros(shape, dtype=np.int32)  # (durum, eylem) ziyaret sayısı

    def discretize(self, obs):
        ratio = (obs[:6] - LOWS) / (HIGHS - LOWS)
        idx = np.clip((ratio * self.bins).astype(int), 0, self.bins - 1)
        return tuple(int(i) for i in idx) + (int(obs[6]), int(obs[7]))

    def act(self, obs):
        if self.rng.random() < self.epsilon:                  # keşif
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q[self.discretize(obs)]))   # sömürü

    def update(self, obs, action, reward, next_obs, terminated):
        s, s2 = self.discretize(obs), self.discretize(next_obs)
        sa = s + (action,)
        target = reward if terminated else reward + self.gamma * np.max(self.q[s2])
        self.visits[sa] += 1
        lr = max(self.alpha, 1.0 / np.sqrt(self.visits[sa]))
        self.q[sa] += lr * (target - self.q[sa])

    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, self.q)

    def load(self, path):
        q = np.load(path)
        if q.shape != self.q.shape:
            raise ValueError(f"Model boyutu uyumsuz: {q.shape} != {self.q.shape}. "
                             "Ayarlar değişmiş, modeli yeniden eğit.")
        self.q = q
