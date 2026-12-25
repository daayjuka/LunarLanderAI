| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -182.4 ± 12.4 | 0.0 ± 0.0% | — |
| DQN (decay 0.99) | 1000 | 222.5 ± 20.3 | 73.6 ± 16.8% | 586 ± 59 (5/5 seeds) |
| DQN (decay 0.995) | 1000 | 229.5 ± 6.2 | 81.0 ± 5.2% | 502 ± 29 (5/5 seeds) |
| DQN (decay 0.999) | 1000 | 133.7 ± 88.6 | 48.6 ± 27.9% | — (0/5 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
