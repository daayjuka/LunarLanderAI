| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -181.7 ± 8.5 | 0.0 ± 0.0% | — |
| Q-learning | 20000 | 153.8 ± 17.5 | 58.0 ± 3.6% | 11412 ± 700 (3/3 seeds) |
| Q-learning (tuned) | 20000 | 212.7 ± 10.7 | 81.7 ± 4.5% | 11123 ± 775 (3/3 seeds) |
| DQN | 1000 | 227.6 ± 10.4 | 81.3 ± 7.3% | 522 ± 18 (3/3 seeds) |
| DQN (tuned) | 1000 | 242.2 ± 7.0 | 85.7 ± 4.0% | 530 ± 66 (3/3 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
