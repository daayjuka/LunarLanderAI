import argparse
import os

import gymnasium as gym

from agents import QLearningAgent, RandomAgent
from evaluate import evaluate
from train import train

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")


def parse_args():
    p = argparse.ArgumentParser(description="LunarLander ajan testi")
    p.add_argument("--agent", choices=["random", "qlearning"], default="random")
    p.add_argument("--mode", choices=["train", "eval"], default="eval")
    p.add_argument("--model", type=str, default="qlearning.npy", help="QLearning ajanı için model dosyası")
    p.add_argument("--episodes", type=int, default=None,
                   help="Bölüm sayısı (varsayılan: train=20000, eval=10)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--render", action="store_true", help="Pencerede göster")
    return p.parse_args()


def make_agent(name, env, seed):
    if name == "random":
        return RandomAgent(env.action_space, seed=seed)
    if name == "qlearning":
        return QLearningAgent(env.action_space, seed=seed)
    raise ValueError(f"Bilinmeyen ajan: {name}")


def main():
    args = parse_args()
    if args.episodes is None:
        args.episodes = 1000 if args.mode == "train" else 10
    if args.mode == "train" and args.agent == "random":
        raise SystemExit("Random ajan eğitilemez; --mode eval kullan.")
    model_path = os.path.join(MODEL_DIR, args.model)

    env = gym.make("LunarLander-v3", render_mode="human" if args.render else None)
    try:
        agent = make_agent(args.agent, env, args.seed)
        _path = os.path.dirname(model_path)
        if args.mode == "train":
            train(env, agent, episodes=args.episodes, seed=args.seed)
            agent.save(model_path)
            print(f"\nModel kaydedildi: {args.model}")
            return

        if args.agent == "qlearning":
            if not os.path.exists( _path ):
                raise SystemExit(f"Model bulunamadı: {args.model} (önce --mode train ile eğit)")
            agent.load(model_path)
            agent.epsilon = 0.0  # değerlendirmede keşif kapalı
        evaluate(env, agent, episodes=args.episodes, seed=args.seed)
    finally:
        env.close()


if __name__ == "__main__":
    main()
