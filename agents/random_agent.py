import gymnasium as gym
import numpy as np
import os



class RandomAgent:
    #AJAN RASTGELE HARETEK EDER

    def __init__(self, action_space: gym.Space, seed: int | None = None):
        self.action_space = action_space
        self.action_space.seed(seed)

    def act(self, observation):
        return self.action_space.sample()

