| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -181.2 ± 5.6 | 0.0 ± 0.0% | — |
| DQN | 1000 | 229.1 ± 7.8 | 80.0 ± 6.5% | 522 ± 18 (3/3 seeds) |
| DQN + penalty | 1000 | 231.2 ± 5.5 | 78.7 ± 5.6% | 580 ± 27 (3/3 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
