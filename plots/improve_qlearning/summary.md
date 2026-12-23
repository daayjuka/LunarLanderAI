| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -181.2 ± 5.6 | 0.0 ± 0.0% | — |
| Q-learning (α min 0.05) | 20000 | 160.6 ± 5.3 | 58.7 ± 4.8% | 11412 ± 700 (3/3 seeds) |
| Q-learning (α min 0.01) | 20000 | 212.2 ± 7.5 | 83.0 ± 1.4% | 11123 ± 775 (3/3 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
