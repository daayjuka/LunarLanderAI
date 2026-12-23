"""Bir ajanı birden fazla seed ile eğitir, en iyi modeli değerlendirir ve
sonuçları results/<isim>/ altına kaydeder. Grafikler için plot.py'ye bak.

Örnekler:
  uv run experiments.py --agent random --seeds 0 1 2
  uv run experiments.py --agent qlearning --seeds 0 1 2 --episodes 20000
  uv run experiments.py --agent dqn --seeds 0 1 2 --episodes 1000
  # Tasarım tercihi deneyi (ablation): hiperparametreyi değiştir, farklı isimle kaydet
  uv run experiments.py --agent dqn --seeds 0 1 2 --name dqn_decay0.99 --set epsilon_decay=0.99
"""
import argparse
import ast
import json
import os

import gymnasium as gym
import numpy as np

from agents import DQNAgent, QLearningAgent, RandomAgent
from training import evaluate, train

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL_EXT = {"qlearning": ".npy", "dqn": ".pt"}
EVAL_SEED_OFFSET = 100_000  # değerlendirme, eğitimde görülmeyen başlangıç durumlarında yapılır


def parse_args():
    p = argparse.ArgumentParser(description="Çok seed'li deney çalıştırıcı")
    p.add_argument("--agent", choices=["random", "qlearning", "dqn"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=1000, help="Eğitim bölüm sayısı")
    p.add_argument("--eval-episodes", type=int, default=100, help="Değerlendirme bölüm sayısı")
    p.add_argument("--name", default=None, help="Sonuç klasörü adı (varsayılan: ajan adı)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="Ajan hiperparametrelerini değiştir, ör. epsilon_decay=0.99 lr=1e-3")
    p.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    p.add_argument("--custom-reward", action="store_true",
               help="Use custom reward function during training")
    p.add_argument("--ground-penalty", action="store_true",
                   help="Penalise firing engines while both legs are on the ground (training only)")
    return p.parse_args()


def parse_overrides(pairs):
    out = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


def make_agent(name, env, seed, overrides):
    if name == "random":
        return RandomAgent(env.action_space, seed=seed)
    if name == "qlearning":
        return QLearningAgent(env.action_space, seed=seed, **overrides)
    return DQNAgent(env.observation_space, env.action_space, seed=seed, **overrides)


def run_seed(args, overrides, run_dir, seed):
    env = gym.make("LunarLander-v3")
    try:
        agent = make_agent(args.agent, env, seed, overrides)
        eval_seed = EVAL_SEED_OFFSET + 1000 * seed
        result = {}
        if isinstance(agent, (QLearningAgent, DQNAgent)):
            model_path = os.path.join(run_dir, f"seed{seed}_model{MODEL_EXT[args.agent]}")
            hist = train(env,agent,episodes=args.episodes,seed=seed,save_path=model_path,use_custom_reward=args.custom_reward,
                         use_ground_penalty=args.ground_penalty)
            result.update(train_rewards=hist["rewards"], epsilons=hist["epsilons"],
                          best_ep=-1 if hist["best_ep"] is None else hist["best_ep"])
            agent.load(model_path)  # en iyi model değerlendirilir
            agent.epsilon = 0.0
        result["eval_rewards"] = evaluate(env, agent, episodes=args.eval_episodes,
                                          seed=eval_seed, verbose=False)
        np.savez(os.path.join(run_dir, f"seed{seed}.npz"), **result)
        ev = result["eval_rewards"]
        print(f"[{args.name} seed {seed}] değerlendirme: {ev.mean():.1f} ± {ev.std():.1f}  "
              f"başarı (≥200) = {np.mean(ev >= 200) * 100:.0f}%")
    finally:
        env.close()


def main():
    args = parse_args()
    args.name = args.name or args.agent
    overrides = parse_overrides(args.set)
    run_dir = os.path.join(args.results_dir, args.name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump({
            "agent": args.agent,
            "seeds": args.seeds,
            "episodes": args.episodes,
            "eval_episodes": args.eval_episodes,
            "overrides": overrides,
            "custom_reward": args.custom_reward,
            "ground_penalty": args.ground_penalty
        }, f, indent=2)
    for seed in args.seeds:
        print(f"\n=== {args.name}: seed {seed} ===")
        run_seed(args, overrides, run_dir, seed)


if __name__ == "__main__":
    main()
