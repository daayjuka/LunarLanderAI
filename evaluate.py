import numpy as np


def evaluate(env, agent, episodes: int = 10, seed: int | None = None, verbose: bool = True):
    """Ajanı verilen ortamda `episodes` bölüm çalıştırır ve bölüm ödüllerini döndürür."""
    rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        total, steps, done = 0.0, 0, False
        while not done:
            action = agent.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += reward
            steps += 1
            done = terminated or truncated
        rewards.append(total)
        if verbose:
            print(f"Bölüm {ep + 1:3d}: ödül = {total:8.2f}  adım = {steps}")

    rewards = np.array(rewards)
    if verbose:
        print(f"\nOrtalama: {rewards.mean():.2f} ± {rewards.std():.2f}  "
              f"(min {rewards.min():.2f}, max {rewards.max():.2f})")
    return rewards
