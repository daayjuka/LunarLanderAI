import gymnasium as gym


class RandomAgent:
    """Gözlemi yok sayıp eylem uzayından rastgele eylem seçen ajan (baseline)."""

    def __init__(self, action_space: gym.Space, seed: int | None = None):
        self.action_space = action_space
        self.action_space.seed(seed)

    def act(self, observation):
        return self.action_space.sample()
