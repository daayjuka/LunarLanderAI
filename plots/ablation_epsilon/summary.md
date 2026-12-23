| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -181.2 ± 5.6 | 0.0 ± 0.0% | — |
| DQN (decay 0.99) | 1000 | 213.8 ± 22.1 | 66.0 ± 17.1% | 586 ± 3 (3/3 seeds) |
| DQN (decay 0.995) | 1000 | 229.1 ± 7.8 | 80.0 ± 6.5% | 522 ± 18 (3/3 seeds) |
| DQN (decay 0.999) | 1000 | 87.0 ± 87.4 | 32.0 ± 24.5% | — (0/3 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
