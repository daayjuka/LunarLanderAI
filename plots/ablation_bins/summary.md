| Method | Train episodes | Eval return | Success rate (≥200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | -182.4 ± 12.4 | 0.0 ± 0.0% | — |
| Coarse bins | 20000 | 126.2 ± 75.6 | 42.8 ± 20.4% | — (0/5 seeds) |
| Default bins | 20000 | 171.2 ± 17.1 | 62.6 ± 8.5% | 11617 ± 1163 (5/5 seeds) |
| Fine bins | 20000 | 88.7 ± 16.0 | 27.2 ± 5.1% | — (0/5 seeds) |

Mean ± std over seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0) using the best checkpoint from training.
