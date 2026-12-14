# LunarLanderAI
## Kurulum

Proje [uv](https://docs.astral.sh/uv/) ile yönetiliyor:

```bash
uv sync
```

## Çalıştırma

```bash
uv run main.py --agent qlearning --mode train
uv run main.py --agent qlearning --mode eval --render
uv run main.py --agent dqn --mode train
uv run main.py --agent dqn --mode eval --render
```

## Deneyler ve grafikler

Her yöntem birden fazla seed ile eğitilir, en iyi model 100 bölümde (ε = 0) değerlendirilir ve sonuçlar `results/<isim>/` altına kaydedilir:

```bash
uv run experiments.py --agent random --seeds 0 1 2
uv run experiments.py --agent qlearning --seeds 0 1 2 --episodes 20000
uv run experiments.py --agent dqn --seeds 0 1 2 --episodes 1000
uv run plot.py --log-x        # plots/*.png ve results/summary.md
```

Tasarım tercihi deneyleri (ablation) için hiperparametreyi değiştirip farklı isimle kaydet, sonra sadece ilgili koşuları çiz:

```bash
uv run experiments.py --agent dqn --seeds 0 1 2 --name dqn_decay0.99 --set epsilon_decay=0.99
uv run plot.py --runs random dqn dqn_decay0.99 --prefix ablation_eps --labels dqn_decay0.99="DQN (ε decay 0.99)"
```
