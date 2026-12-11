import argparse

import gymnasium as gym

from agents import RandomAgent
from evaluate import evaluate


def parse_args():
    p = argparse.ArgumentParser(description="LunarLander ajan testi")
    p.add_argument("--agent", choices=["random"], default="random")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--render", action="store_true", help="Pencerede göster")
    return p.parse_args()


def make_agent(name, env, seed):
    if name == "random":
        return RandomAgent(env.action_space, seed=seed)
    raise ValueError(f"Bilinmeyen ajan: {name}")


def main():
    args = parse_args()
    env = gym.make("LunarLander-v3", render_mode="human" if args.render else None)
    try:
        agent = make_agent(args.agent, env, args.seed)
        evaluate(env, agent, episodes=args.episodes, seed=args.seed)
    finally:
        env.close()


if __name__ == "__main__":
    main()
