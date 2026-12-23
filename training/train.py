
import os
import numpy as np
from training.reward import custom_reward, ground_engine_penalty

def train(env, agent, episodes=10000, seed=None,log_every=100, save_path=None, window=100, use_custom_reward=False, save_checkpoints=False,
          use_ground_penalty=False):
    """Ajanı eğitir. save_path verilirse son `window` bölümün ortalaması
    rekor kırdıkça model oraya kaydedilir (en iyi model saklanır)."""
    rewards, epsilons = [], []
    best_avg, best_ep = -np.inf, None
    checkpoints = {
    max(1, int(episodes * 0.1)): "early",
    max(1, int(episodes * 0.5)): "middle",
    episodes: "final"
    }
    for ep in range(episodes):
        obs, _ = env.reset(seed=None if seed is None else seed + ep)
        total, done = 0.0, False
        while not done:
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            learning_reward = reward
            if use_custom_reward:
                learning_reward = custom_reward(reward, next_obs)
            if use_ground_penalty:
                learning_reward = ground_engine_penalty(learning_reward, obs, action)
            agent.update(obs, action, learning_reward, next_obs, terminated)
            obs, total = next_obs, total + reward
            done = terminated or truncated
        epsilons.append(agent.epsilon)  # bu bölümde kullanılan ε
        agent.decay_epsilon()
        rewards.append(total)
        if save_checkpoints and save_path is not None:
            if (ep + 1) in checkpoints:
                stage = checkpoints[ep + 1]
                base, ext = os.path.splitext(save_path)
                checkpoint_path = f"{base}_{stage}{ext}"
                agent.save(checkpoint_path)

                print(f"Checkpoint saved: {checkpoint_path}")
                
        if save_path is not None and len(rewards) >= window:
            avg = np.mean(rewards[-window:])
            if avg > best_avg:
                best_avg, best_ep = avg, ep + 1
                agent.save(save_path)

        if (ep + 1) % log_every == 0:
            best = f"  en iyi = {best_avg:.1f} (bölüm {best_ep})" if best_ep else ""
            print(f"Bölüm {ep+1}: son {log_every} ort. = {np.mean(rewards[-log_every:]):.1f}  ε = {agent.epsilon:.3f}{best}")

    # Pencere hiç dolmadıysa (çok kısa eğitim) son hali kaydet
    if save_path is not None and best_ep is None:
        agent.save(save_path)
    return {"rewards": np.array(rewards), "epsilons": np.array(epsilons),
            "best_avg": best_avg, "best_ep": best_ep}
