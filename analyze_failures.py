"""Kayıtlı modelleri değerlendirme bölümlerinde yeniden oynatır ve her bölümün
nasıl bittiğini sınıflandırır (başarı / düşük puanlı iniş / süre dolması / kaza).

Örnek:
  uv run analyze_failures.py                        # random, qlearning, dqn -> plots/main/
  uv run analyze_failures.py --runs dqn dqn_penalty --prefix ablation_reward
"""
import argparse
import json
import os

import gymnasium as gym
import numpy as np

from agents import DQNAgent, QLearningAgent
from experiments import EVAL_SEED_OFFSET, MODEL_EXT, make_agent
from plot import DEFAULT_LABELS, ROOT, SOLVED, TEXT, plt

# Son test için ayrılmış başlangıçlar: eğitimde ve ayar seçerken hiç kullanılmadı
FRESH_SEED_OFFSET = 200_000

# (anahtar, grafikteki ad, renk, yazı rengi)
OUTCOMES = [
    ("success", "Solved (≥ 200)", "#257de0", "white"),
    ("landed_low", "Landed, return < 200", "#9dc8f7", TEXT),
    ("timeout_ground", "Time limit, on the ground", "#f2a600", TEXT),
    ("timeout_air", "Time limit, in the air", "#ee7fac", TEXT),
    ("out", "Flew out of bounds", "#b3b3b3", TEXT),
    ("crash", "Crashed", "#4d4d4d", "white"),
]


def play(env, agent, seed):
    obs, _ = env.reset(seed=seed)
    total, steps, touchdown, after = 0.0, 0, None, 0
    while True:
        action = agent.act(obs)
        after += touchdown is not None and action != 0  # inişten sonra motor kullanımı
        obs, reward, terminated, truncated, _ = env.step(action)
        total, steps = total + reward, steps + 1
        if touchdown is None and obs[6] and obs[7]:
            touchdown = steps
        if terminated or truncated:
            break
    if total >= SOLVED:
        kind = "success"
    elif terminated and reward == 100:
        kind = "landed_low"
    elif terminated:
        kind = "out" if abs(obs[0]) >= 1 else "crash"
    else:
        kind = "timeout_ground" if obs[6] and obs[7] else "timeout_air"
    return {"kind": kind, "return": total, "steps": steps, "x": float(obs[0]), "after": after,
            "timeout": not terminated}


def analyze(results_dir, name, fresh=False):
    run_dir = os.path.join(results_dir, name)
    with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    episodes = []
    for seed in cfg["seeds"]:
        env = gym.make("LunarLander-v3")
        agent = make_agent(cfg["agent"], env, seed, cfg["overrides"])
        if isinstance(agent, (QLearningAgent, DQNAgent)):
            agent.load(os.path.join(run_dir, f"seed{seed}_model{MODEL_EXT[cfg['agent']]}"))
            agent.epsilon = 0.0
        saved = np.load(os.path.join(run_dir, f"seed{seed}.npz"))["eval_rewards"]
        offset = FRESH_SEED_OFFSET if fresh else EVAL_SEED_OFFSET
        eps = [play(env, agent, offset + 1000 * seed + i) for i in range(len(saved))]
        env.close()
        returns = np.array([e["return"] for e in eps])
        if fresh:
            np.savez(os.path.join(run_dir, f"fresh_seed{seed}.npz"), eval_rewards=returns)
        # Aynı model + aynı başlangıçlar: ödüller deneydekiyle birebir aynı olmalı
        elif not np.allclose(returns, saved):
            print(f"Uyarı: {name} seed {seed} deneydeki ödülleri birebir üretmedi")
        episodes += eps
    return episodes


def main():
    p = argparse.ArgumentParser(description="Başarısızlık analizi")
    p.add_argument("--runs", nargs="+", default=["random", "qlearning", "dqn"])
    p.add_argument("--labels", nargs="*", default=[], metavar="RUN=LABEL")
    p.add_argument("--prefix", default="main", help="Çıktı alt klasörü: plots/<prefix>/")
    p.add_argument("--fresh", action="store_true",
                   help="Hiç kullanılmamış başlangıçlarla ölç, sonra plot.py --fresh ile çiz")
    p.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    p.add_argument("--plots-dir", default=os.path.join(ROOT, "plots"))
    args = p.parse_args()
    labels = {**{r: DEFAULT_LABELS.get(r, r) for r in args.runs},
              **dict(pair.split("=", 1) for pair in args.labels)}
    out_dir = os.path.join(args.plots_dir, args.prefix)
    os.makedirs(out_dir, exist_ok=True)

    rows = ["| Method | " + " | ".join(o[1] for o in OUTCOMES) + " |", "|---" * (len(OUTCOMES) + 1) + "|"]
    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.65 * len(args.runs)))
    for y, name in enumerate(args.runs):
        eps = analyze(args.results_dir, name, args.fresh)
        shares = [100 * np.mean([e["kind"] == k for e in eps]) for k, *_ in OUTCOMES]
        rows.append(f"| {labels[name]} | " + " | ".join(f"{s:.1f}%" for s in shares) + " |")
        left = 0.0
        for (_, text, color, ink), share in zip(OUTCOMES, shares):
            ax.barh(y, share, left=left, color=color, edgecolor="white", linewidth=2, height=0.62,
                    label=text if y == 0 else None)
            if share >= 4:
                ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center",
                        color=ink, fontsize=9)
            left += share
        ground = [e for e in eps if e["kind"] == "timeout_ground"]
        n_timeout = sum(e["timeout"] for e in eps)
        print(f"{name}: {len(eps)} bölüm, süre dolan {n_timeout} (200 üstü olanlar dahil)")
        if ground:
            print(f"   yerde süre dolan {len(ground)}: inişten sonra ortalama "
                  f"{np.mean([e['after'] for e in ground]):.0f} motor ateşlemesi, "
                  f"ortalama |x| = {np.mean([abs(e['x']) for e in ground]):.2f}")
    ax.set_yticks(range(len(args.runs)), [labels[r] for r in args.runs])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of evaluation episodes (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title("How evaluation episodes end", pad=44)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9, borderaxespad=0.2)
    fig.savefig(os.path.join(out_dir, "outcomes.png"), dpi=150, bbox_inches="tight", pad_inches=0.2)
    with open(os.path.join(out_dir, "outcomes.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
