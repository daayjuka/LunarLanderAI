import argparse
import os

import gymnasium as gym

from agents import DQNAgent, QLearningAgent, RandomAgent
from training import evaluate, train

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
DEFAULT_MODELS = {"qlearning": "qlearning.npy", "dqn": "dqn.pt"}


def parse_args():
    p = argparse.ArgumentParser(description="LunarLander ajan testi")
    p.add_argument("--agent", choices=["random", "qlearning", "dqn"], default="random")
    p.add_argument("--mode", choices=["train", "eval"], default="eval")
    p.add_argument("--model", type=str, default=None,
                   help="Model dosyası (varsayılan: qlearning.npy / dqn.pt)")
    p.add_argument("--episodes", type=int, default=None,
                   help="Bölüm sayısı (varsayılan: train=1000, eval=10)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--render", action="store_true", help="Pencerede göster")
    p.add_argument("--custom-reward", action="store_true", help="Enable custom reward penalties")
    p.add_argument("--ground-penalty", action="store_true",
                   help="Penalise firing engines while both legs are on the ground")
    p.add_argument("--checkpoints", action="store_true", help="Save early, middle and final checkpoints")
    return p.parse_args()


def make_agent(name, env, seed):
    if name == "random":
        return RandomAgent(env.action_space, seed=seed)
    if name == "qlearning":
        return QLearningAgent(env.action_space, seed=seed)
    if name == "dqn":
        return DQNAgent(env.observation_space, env.action_space, seed=seed)
    raise ValueError(f"Bilinmeyen ajan: {name}")


def main():
    args = parse_args()
    if args.episodes is None:
        args.episodes = 1000 if args.mode == "train" else 10
    if args.mode == "train" and args.agent == "random":
        raise SystemExit("Random ajan eğitilemez; --mode eval kullan.")
    if args.model is None:
        args.model = DEFAULT_MODELS.get(args.agent, "")
    model_path = os.path.join(MODEL_DIR, args.model)

    env = gym.make("LunarLander-v3", render_mode="human" if args.render else None)
    try:
        agent = make_agent(args.agent, env, args.seed)
        if args.mode == "train":
            assert isinstance(agent, (QLearningAgent, DQNAgent))
            result = train(env, agent, episodes=args.episodes,
               seed=args.seed, save_path=model_path,
               use_custom_reward=args.custom_reward,
               save_checkpoints=args.checkpoints,
               use_ground_penalty=args.ground_penalty)
            best_avg, best_ep = result["best_avg"], result["best_ep"]
            if best_ep is None:
                print(f"\nModel kaydedildi: {args.model} (eğitim 100 bölümden kısa, son hali)")
            else:
                print(f"\nEn iyi model kaydedildi: {args.model} "
                      f"(bölüm {best_ep}, son 100 ort. = {best_avg:.1f})")
            return

        if isinstance(agent, (QLearningAgent, DQNAgent)):
            if not os.path.exists(model_path):
                raise SystemExit(f"Model bulunamadı: {args.model} (önce --mode train ile eğit)")
            agent.load(model_path)
            agent.epsilon = 0.0  # değerlendirmede keşif kapalı
        evaluate(env, agent, episodes=args.episodes, seed=args.seed)
    finally:
        env.close()


if __name__ == "__main__":
    main()
