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
```
