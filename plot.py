"""results/ altındaki deney sonuçlarından grafikleri ve özet tabloyu üretir.

Örnekler:
  uv run plot.py                                   # random, qlearning, dqn -> plots/main/
  uv run plot.py --runs random dqn dqn_decay0.99 --prefix ablation_eps
  uv run plot.py --labels dqn="DQN" qlearning="Q-learning (tabular)"
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
SOLVED = 200.0

# Renkler: kategorik slotlar sabit sırayla atanır; random taban çizgisi nötr gri
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
BASELINE = "#8a8a8a"
TEXT, TEXT_2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
DEFAULT_LABELS = {"random": "Random", "qlearning": "Q-learning", "dqn": "DQN"}

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT_2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "xtick.major.size": 0, "ytick.major.size": 0,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.labelcolor": TEXT,
})


def parse_args():
    p = argparse.ArgumentParser(description="Deney sonuçlarını çiz")
    p.add_argument("--runs", nargs="+", default=["random", "qlearning", "dqn"],
                   help="Çizilecek koşular (results/ altındaki klasör adları)")
    p.add_argument("--labels", nargs="*", default=[], metavar="RUN=LABEL")
    p.add_argument("--prefix", default="main",
                   help="Çıktı alt klasörü, ör. ablation_eps -> plots/ablation_eps/")
    p.add_argument("--log-x", action="store_true",
                   help="Öğrenme eğrisinde log x ekseni (bölüm sayıları çok farklıysa)")
    p.add_argument("--fresh", action="store_true",
                   help="Final skorları analyze_failures.py --fresh ile ölçülen yeni başlangıçlardan al")
    p.add_argument("--window", type=int, default=100, help="Kayan ortalama penceresi")
    p.add_argument("--results-dir", default=os.path.join(ROOT, "results"))
    p.add_argument("--plots-dir", default=os.path.join(ROOT, "plots"))
    return p.parse_args()


def load_runs(results_dir, names, fresh=False):
    if names is None:
        names = sorted(d for d in os.listdir(results_dir)
                       if os.path.exists(os.path.join(results_dir, d, "config.json")))
        order = {"random": 0, "qlearning": 1, "dqn": 2}  # renkler de bu sırayla atanır
        names.sort(key=lambda n: (order.get(n, 3), n))
    runs = []
    for name in names:
        d = os.path.join(results_dir, name)
        with open(os.path.join(d, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        paths = sorted(glob.glob(os.path.join(d, "seed*.npz")))
        seeds = [dict(np.load(p)) for p in paths]
        if fresh:
            for s, p in zip(seeds, paths):
                s.update(np.load(os.path.join(d, "fresh_" + os.path.basename(p))))
        if not seeds:
            print(f"Uyarı: {name} içinde sonuç yok, atlanıyor")
            continue
        runs.append({"name": name, "cfg": cfg, "seeds": seeds,
                     "learns": "train_rewards" in seeds[0]})
    return runs


def moving_average(x, w):
    return np.convolve(x, np.ones(w) / w, mode="valid")


def assign_colors(runs):
    # Ana yöntemlerin rengi her grafikte aynı kalır, varyantlar sonraki renkleri alır
    fixed = {"random": BASELINE, "qlearning": SERIES[0], "dqn": SERIES[1]}
    spare = iter(SERIES[2:])
    for r in runs:
        r["color"] = fixed.get(r["name"]) or next(spare)


def seed_curves(run, w):
    curves = [moving_average(s["train_rewards"], w) for s in run["seeds"]]
    n = min(len(c) for c in curves)
    return np.stack([c[:n] for c in curves])


def label_line_ends(ax, items, min_gap_frac=0.06):
    """Çizgi sonlarına isim yazar; çakışmayı önlemek için etiketleri dikeyde iter."""
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    items = sorted(items, key=lambda t: t[1])
    groups = []  # çakışan etiketler, gerçek değerlerinin ortasına dizilir
    for _, y, _, _ in items:
        groups.append([y])
        while len(groups) > 1:
            a, b = groups[-2], groups[-1]
            top = np.mean(a) + gap * (len(a) - 1) / 2
            bottom = np.mean(b) - gap * (len(b) - 1) / 2
            if bottom - top >= gap:
                break
            groups[-2:] = [a + b]
    ys = [np.mean(g) + gap * (i - (len(g) - 1) / 2) for g in groups for i in range(len(g))]
    for (x, _, text, _), y in zip(items, ys):
        ax.annotate(text, xy=(x, y), xytext=(6, 0), textcoords="offset points",
                    va="center", ha="left", color=TEXT, fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))


def plot_learning_curves(runs, labels, w, path, log_x=False):
    fig, ax = plt.subplots(figsize=(9, 5))
    ends = []
    x_max = 0
    for r in runs:
        if not r["learns"]:
            continue
        curves = seed_curves(r, w)
        mean, std = curves.mean(0), curves.std(0)
        x = np.arange(w, w + len(mean))
        x_max = max(x_max, x[-1])
        ax.fill_between(x, mean - std, mean + std, color=r["color"], alpha=0.18, lw=0)
        ax.plot(x, mean, color=r["color"], lw=2,
                label=f"{labels[r['name']]} (n={len(r['seeds'])} seeds)")
        ends.append((x[-1], mean[-1], labels[r["name"]], r["color"]))

    for r in runs:  # random: değerlendirme ödüllerinden yatay taban çizgisi
        if r["learns"]:
            continue
        seed_means = np.array([s["eval_rewards"].mean() for s in r["seeds"]])
        m, sd = seed_means.mean(), seed_means.std()  # diğer eğrilerle aynı: seed'ler arası std
        ax.axhspan(m - sd, m + sd, color=BASELINE, alpha=0.12, lw=0)
        ax.axhline(m, color=BASELINE, lw=1.5, ls="--", label=f"{labels[r['name']]} baseline")
        ends.append((x_max, m, labels[r["name"]], BASELINE))

    ax.axhline(SOLVED, color=TEXT_2, lw=1, ls=":")
    ax.annotate("solved (200)", xy=(0, SOLVED), xycoords=("axes fraction", "data"),
                xytext=(4, 4), textcoords="offset points", color=TEXT_2, fontsize=9)
    ax.set_xlabel("Training episode")
    ax.set_ylabel(f"Return (moving average, {w} episodes)")
    if log_x:
        ax.set_xscale("log")
        ax.set_xlim(w * 0.9, x_max * 1.6 if x_max else 10)
    else:
        ax.set_xlim(0, x_max * 1.12 if x_max else 1)
    label_line_ends(ax, ends)
    n_rows = -(-len(ax.get_legend_handles_labels()[0]) // 3)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=9,
              borderaxespad=0.2, handlelength=2.5)
    ax.set_title("Learning curves: mean ± std over seeds", pad=14 + 16 * n_rows)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def plot_final_returns(runs, labels, path):
    fig, ax = plt.subplots(figsize=(max(5, 1.6 * len(runs) + 2), 4.8))
    rng = np.random.default_rng(0)
    for i, r in enumerate(runs):
        all_eps = np.concatenate([s["eval_rewards"] for s in r["seeds"]])
        seed_means = np.array([s["eval_rewards"].mean() for s in r["seeds"]])
        jitter = rng.uniform(-0.18, 0.18, len(all_eps))
        ax.scatter(i + jitter, all_eps, s=8, color=r["color"], alpha=0.25, lw=0)
        # ortalama ± std: noktaların sağında, üst üste binmesin
        ax.errorbar(i + 0.3, seed_means.mean(), yerr=seed_means.std(), fmt="_", ms=14,
                    color=TEXT, ecolor=TEXT, elinewidth=1.5, capsize=5, zorder=3)
        ax.scatter([i] * len(seed_means), seed_means, s=64, color=r["color"],
                   edgecolor="white", linewidth=2, zorder=4)
        ax.annotate(f"{seed_means.mean():.0f} ± {seed_means.std():.0f}",
                    xy=(i + 0.3, seed_means.mean()), xytext=(10, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    ax.axhline(SOLVED, color=TEXT_2, lw=1, ls=":")
    ax.annotate("solved (200)", xy=(0, SOLVED), xycoords=("axes fraction", "data"),
                xytext=(4, 4), textcoords="offset points", ha="left", color=TEXT_2, fontsize=9)
    ax.set_xticks(range(len(runs)), [labels[r["name"]] for r in runs])
    ax.grid(axis="x", visible=False)
    ax.set_xlim(-0.6, len(runs) - 0.05)
    ax.set_ylabel("Evaluation return (greedy policy)")
    ax.set_title("Final performance", pad=22)
    ax.text(0, 1.015, "small dots = episodes · large dots = seed means · bar = mean ± std over seeds",
            transform=ax.transAxes, fontsize=8, color=TEXT_2, va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

def plot_success_rate(runs, labels, path):
    fig, ax = plt.subplots(figsize=(9, 4.8))

    for i, r in enumerate(runs):
        rates = np.array([
            np.mean(s["eval_rewards"] >= SOLVED) * 100
            for s in r["seeds"]
        ])

        mean = rates.mean()
        std = rates.std()

        ax.bar(
            i, mean,
            yerr=std,
            color=r["color"],
            capsize=5,
            width=0.6
        )

        ax.text(
            i, mean + std + 2,
            f"{mean:.1f}%",
            ha="center",
            fontweight="bold"
        )

    ax.set_xticks(
        range(len(runs)),
        [labels[r["name"]] for r in runs]
    )
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("Success Rate (Return ≥ 200)")
    ax.grid(axis="x", visible=False)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_epsilon(runs, labels, path):
    learners = [r for r in runs if r["learns"]]
    if not learners:
        return
    fig, ax = plt.subplots(figsize=(9, 3.6))
    drawn = []  # aynı programı kullananlar tek çizgide, ortak etiketle
    for r in learners:
        eps = r["seeds"][0]["epsilons"]  # ε programı seed'den bağımsız
        same = next((d for d in drawn if np.array_equal(d[0], eps)), None)
        if same:
            same[2].append(labels[r["name"]])
        else:
            drawn.append((eps, r["color"], [labels[r["name"]]]))
    for eps, color, names in drawn:
        ax.plot(np.arange(1, len(eps) + 1), eps, color=color, lw=2, label=" = ".join(names))
    ax.set_xlabel("Training episode")
    ax.set_ylabel("ε (exploration rate)")
    ax.set_ylim(0, 1.05)
    ax.set_title("ε-greedy exploration schedule")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)

def episodes_to_converge(rewards, w):
    ma = moving_average(rewards, w)
    hit = np.nonzero(ma >= SOLVED)[0]
    return int(hit[0] + w) if len(hit) else None


def fmt(values, digits=1):
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.{digits}f} ± {values.std():.{digits}f}"


def write_summary(runs, labels, w, path):
    rows = ["| Method | Train episodes | Eval return | Success rate (≥200) | "
            f"Episodes to converge (MA{w} ≥ 200) |",
            "|---|---|---|---|---|"]
    for r in runs:
        means = [s["eval_rewards"].mean() for s in r["seeds"]]
        succ = [np.mean(s["eval_rewards"] >= SOLVED) * 100 for s in r["seeds"]]
        if r["learns"]:
            conv = [episodes_to_converge(s["train_rewards"], w) for s in r["seeds"]]
            hit = [c for c in conv if c is not None]
            conv_txt = (fmt(hit, 0) if hit else "—") + f" ({len(hit)}/{len(conv)} seeds)"
            train_eps = str(r["cfg"]["episodes"])
        else:
            conv_txt, train_eps = "—", "—"
        rows.append(f"| {labels[r['name']]} | {train_eps} | {fmt(means)} | "
                    f"{fmt(succ)}% | {conv_txt} |")
    n_eval = runs[0]["cfg"]["eval_episodes"] if runs else 0
    note = (f"\nMean ± std over seeds. Each seed is evaluated for {n_eval} episodes "
            "with the greedy policy (ε = 0) using the best checkpoint from training.\n")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n" + note)
    print("\n".join(rows))


def main():
    args = parse_args()
    runs = load_runs(args.results_dir, args.runs, args.fresh)
    if not runs:
        raise SystemExit("Çizilecek sonuç yok. Önce experiments.py çalıştır.")
    labels = {r["name"]: DEFAULT_LABELS.get(r["name"], r["name"]) for r in runs}
    labels.update(dict(pair.split("=", 1) for pair in args.labels))
    assign_colors(runs)

    out_dir = os.path.join(args.plots_dir, args.prefix)
    os.makedirs(out_dir, exist_ok=True)
    out = lambda name: os.path.join(out_dir, name)
    plot_learning_curves(runs, labels, args.window, out("learning_curves.png"), args.log_x)
    plot_final_returns(runs, labels, out("final_returns.png"))
    plot_epsilon(runs, labels, out("epsilon_schedule.png"))
    plot_success_rate(runs, labels, out("success_rate.png"))
    write_summary(runs, labels, args.window, out("summary.md"))
    print(f"\nGrafikler kaydedildi: {out_dir}")


if __name__ == "__main__":
    main()
