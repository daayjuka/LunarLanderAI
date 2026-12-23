| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -181.2 ± 5.6 | 0.0 ± 0.0% | — |
| Q-learning | 20000 | 160.6 ± 5.3 | 58.7 ± 4.8% | 11412 ± 700 (3/3 seeds) |
| DQN | 1000 | 229.1 ± 7.8 | 80.0 ± 6.5% | 522 ± 18 (3/3 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
