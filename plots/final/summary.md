| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -182.8 ± 6.7 | 0.0 ± 0.0% | — |
| Q-learning | 20000 | 164.4 ± 20.4 | 60.2 ± 5.2% | 11617 ± 1163 (5/5 seeds) |
| Q-learning (tuned) | 20000 | 202.8 ± 17.6 | 78.4 ± 6.3% | 11507 ± 817 (5/5 seeds) |
| DQN | 1000 | 226.2 ± 8.6 | 78.4 ± 7.0% | 502 ± 29 (5/5 seeds) |
| DQN (tuned) | 1000 | 243.4 ± 5.7 | 86.8 ± 3.5% | 518 ± 60 (5/5 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
