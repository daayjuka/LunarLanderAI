| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -182.4 ± 12.4 | 0.0 ± 0.0% | — |
| Q-learning | 20000 | 171.2 ± 17.1 | 62.6 ± 8.5% | 11617 ± 1163 (5/5 seeds) |
| DQN | 1000 | 229.5 ± 6.2 | 81.0 ± 5.2% | 502 ± 29 (5/5 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
