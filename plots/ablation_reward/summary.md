| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -182.4 ± 12.4 | 0.0 ± 0.0% | — |
| DQN | 1000 | 229.5 ± 6.2 | 81.0 ± 5.2% | 502 ± 29 (5/5 seeds) |
| DQN + penalty | 1000 | 230.0 ± 4.8 | 80.0 ± 4.8% | 569 ± 41 (5/5 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
