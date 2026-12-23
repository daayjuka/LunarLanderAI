| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -181.2 ± 5.6 | 0.0 ± 0.0% | — |
| Coarse bins | 20000 | 113.1 ± 85.9 | 41.7 ± 19.6% | — (0/3 seeds) |
| Default bins | 20000 | 160.6 ± 5.3 | 58.7 ± 4.8% | 11412 ± 700 (3/3 seeds) |
| Fine bins | 20000 | 83.4 ± 18.5 | 27.3 ± 0.9% | — (0/3 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
