import numpy as np

def train(env, agent, episodes=10000, seed=None, log_every=100):
    rewards = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        total, done = 0.0, False
        while not done:
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            agent.update(obs, action, reward, next_obs, terminated)
            obs, total = next_obs, total + reward
            done = terminated or truncated
        agent.decay_epsilon()
        rewards.append(total)
        if (ep + 1) % log_every == 0:
            print(f"Bölüm {ep+1}: son {log_every} ort. = {np.mean(rewards[-log_every:]):.1f}  ε = {agent.epsilon:.3f}")
    return rewards
