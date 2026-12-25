
import argparse

import gymnasium as gym
import numpy as np
from gymnasium.envs.box2d.lunar_lander import heuristic

from training import evaluate

FINAL_SEED_OFFSET = 200_000


class HeuristicAgent:
    def __init__(self, env):
        self.env = env.unwrapped

    def act(self, obs):
        return heuristic(self.env, obs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--episodes", type=int, default=100)
    args = p.parse_args()

    env = gym.make("LunarLander-v3")
    agent = HeuristicAgent(env)
    returns, success = [], []
    for seed in args.seeds:
        r = evaluate(env, agent, episodes=args.episodes,
                     seed=FINAL_SEED_OFFSET + 1000 * seed, verbose=False)
        returns.append(r.mean())
        success.append(np.mean(r >= 200) * 100)
        print(f"seed {seed}: {returns[-1]:.1f}, {success[-1]:.0f}%")
    env.close()
    print(f"Return {np.mean(returns):.1f} +/- {np.std(returns):.1f}, "
          f"success {np.mean(success):.1f} +/- {np.std(success):.1f}%")


if __name__ == "__main__":
    main()
