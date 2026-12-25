# LunarLanderAI: Tabular Q-learning vs. DQN on LunarLander-v3

**CMP4501 Introduction to Artificial Intelligence and Expert Systems, Fall 2026: Course Project**

| Name Surname | Student No |
|---|---|
| Emre Balmumcu | 2201980 |
| Kaan Develioğlu | 2201217 |
| Ceyda Alkan | 2201677 |

**Summary.** We train agents to land the Gymnasium `LunarLander-v3` spacecraft on its landing pad. We compare two value-based methods from the course: **tabular Q-learning** on a discretised state space and a **Deep Q-Network (DQN)**, which approximates Q with a neural network. Both are compared against a **random agent** and a hand-written heuristic. Each method is trained with 5 random seeds and evaluated on 100 unseen start states per seed with the greedy policy. Results are reported as mean ± std over seeds. DQN reaches an average return of **226.2 ± 8.6** (78% of episodes solved) after only 1,000 training episodes. Tabular Q-learning reaches **164.4 ± 20.4** (60%) after 20,000 episodes, and the random agent gets **−182.8 ± 6.7**. Our ablations show:

- The ε decay rate decides whether DQN converges within its budget.
- The discretisation resolution must be neither too coarse nor too fine.
- Lowering the minimum learning rate of Q-learning raises it to **202.8 ± 17.6** (78%).
- A failure analysis showed that DQN often lands but keeps firing its engines until the time limit. A penalty against this improved the return in 4 of 5 seeds (**243.4 ± 5.7**, 87%), but it does not remove the problem.

---

## Contents

1. [Environment and problem](#1-environment-and-problem)
2. [Methods](#2-methods)
3. [Reward and penalty design](#3-reward-and-penalty-design)
4. [Exploration](#4-exploration)
5. [Experiments and comparisons](#5-experiments-and-comparisons)
6. [Results](#6-results)
7. [Videos](#7-videos)
8. [How to run](#8-how-to-run)
9. [References](#references)
10. [Appendix A: Team contributions](#appendix-a-team-contributions)
11. [Appendix B: AI use declaration](#appendix-b-ai-use-declaration)

---

## 1. Environment and problem

### 1.1 The task

[`LunarLander-v3`](https://gymnasium.farama.org/environments/box2d/lunar_lander/) (Gymnasium ≥ 1.4, Box2D physics) simulates a small spacecraft that starts at the top of the screen with a random initial push. The agent must fire its engines to bring the lander to rest on the landing pad between the two flags, at coordinates (0, 0). The terrain around the pad is generated randomly in every episode. The environment counts an episode as **solved when its return is at least 200**.

The problem is hard for three reasons:

- **The state is continuous.** A Q-table over raw states is impossible.
- **The dynamics are unknown.** The agent never sees the physics model $T$.
- **Credit assignment is long.** The landing bonus arrives only at the end of an episode of up to 1,000 steps, and a single bad move near the ground (too fast, too tilted) causes a crash.

<p align="center">
  <img src="plots/environment.gif" alt="A trained DQN agent landing in LunarLander-v3" width="600"><br>
  <em>The environment (Gymnasium 1.4.0), with a trained DQN agent landing (return 273). The purple body is the lander with its two legs, the two yellow flags mark the landing pad, the white area is the terrain, and the red dots are particles from the engines.</em>
</p>

### 1.2 MDP formulation

We model the task as a Markov Decision Process $(\mathcal{S}, \mathcal{A}, P, R, \gamma)$.

| Component | Description |
|---|---|
| **States** $\mathcal{S}$ | $s = (x, y, v_x, v_y, \theta, \omega, c_L, c_R) \in \mathbb{R}^6 \times \lbrace 0,1 \rbrace^2$: position, linear velocity, angle and angular velocity of the lander, and one flag per leg that is 1 if the leg touches the ground. Continuous, 8-dimensional. |
| **Actions** $\mathcal{A}$ | 4 discrete actions: 0 = do nothing, 1 = fire left orientation engine, 2 = fire main engine, 3 = fire right orientation engine. |
| **Transitions** $P(s' \mid s,a)$ | Given by the Box2D physics engine and **unknown to the agent**. The physics are deterministic; randomness comes from the random initial push, the random terrain and small random dispersion of the engine particles. |
| **Reward** $R(s,a,s')$ | Dense shaping reward plus fuel costs and a terminal bonus or penalty (see below). |
| **Discount** $\gamma$ | 0.99 for both methods. |
| **Termination** | The lander crashes (its body touches the ground), flies out of the screen ($\lvert x \rvert \ge 1$), or comes to rest (the Box2D body falls asleep). |
| **Truncation** | After 1,000 steps (Gymnasium `TimeLimit`). |

The state is fully observable and there is no opponent.

**Reward.** Let

```math
\Phi(s) = -100\sqrt{x^2 + y^2} \;-\; 100\sqrt{v_x^2 + v_y^2} \;-\; 100\,\lvert\theta\rvert \;+\; 10\,c_L \;+\; 10\,c_R .
```

The per-step reward is

```math
R(s,a,s') = \begin{cases}
-100 & \text{if the lander crashes or leaves the screen,} \\
+100 & \text{if it comes to rest,} \\
\Phi(s') - \Phi(s) - 0.3\cdot\mathbb{1}[a = 2] - 0.03\cdot\mathbb{1}[a \in \{1,3\}] & \text{otherwise.}
\end{cases}
```

On the terminal step, the ±100 replaces the shaping reward; it is not added to it.

On all other steps, the first term rewards moving closer to the pad, slowing down, staying upright and touching the ground with the legs. It is itself a potential-based shaping term. The next two terms are the fuel costs of the main and side engines.

**Objective.** The agent maximises the expected discounted return

```math
G_t = \sum_{k=0}^{\infty} \gamma^{k}\, r_{t+k+1}.
```

**Termination vs. truncation in the update.** In both methods we stop bootstrapping, i.e. use $Q(s',\cdot) = 0$, **only when the episode is terminated** (crash, out of bounds, at rest). When an episode is cut off by the 1,000-step time limit, the next state is not a real terminal state, so we still bootstrap from it.

---

## 2. Methods

Both methods learn the optimal action-value function

```math
Q^{\ast}(s,a) = \sum_{s'} P(s' \mid s,a)\,\Big[R(s,a,s') + \gamma \max_{a'} Q^{\ast}(s',a')\Big]
```

without knowing $P$, from sampled transitions $(s, a, r, s')$. Once Q is learned, the policy is $\pi(s) = \arg\max_a Q(s,a)$. We chose Q-values rather than state values $V$ because extracting a policy from $V$ requires a one-step look-ahead with the transition model, which we do not have.

### 2.1 Baselines: random agent and hand-written heuristic

The random agent samples an action uniformly from $\mathcal{A}$ at every step. It shows what return is obtained without any learning.

As a second reference point we use the **hand-written heuristic** that Gymnasium ships with LunarLander. It computes a target angle and a target height from the lander's position and velocity and fires the engine that reduces the larger error. It does not learn: its rules and constants were designed by a person who knows the task.

### 2.2 Method A: tabular Q-learning with state discretisation

**State representation.** A Q-table needs a finite state space, so we map each observation to a discrete cell. Each of the six continuous variables $s_i$ is clipped to a range $[l_i, h_i]$ and split into $b_i$ equal-width bins:

```math
\phi_i(s) = \min\!\left(b_i - 1,\; \max\!\left(0,\; \left\lfloor b_i \,\frac{s_i - l_i}{h_i - l_i} \right\rfloor\right)\right), \qquad \phi(s) = \big(\phi_1(s), \dots, \phi_6(s),\; c_L,\; c_R\big).
```

| Variable | $x$ | $y$ | $v_x$ | $v_y$ | $\theta$ | $\omega$ |
|---|---|---|---|---|---|---|
| Range $[l_i, h_i]$ | [−0.6, 0.6] | [−0.1, 1.4] | [−1, 1] | [−1.5, 0.5] | [−0.6, 0.6] | [−1, 1] |
| Bins $b_i$ (default) | 4 | 4 | 5 | 5 | 5 | 5 |

The ranges cover the region where the lander spends almost all of its time. Values outside a range fall into the outermost bin. With the two leg flags this gives $4\cdot4\cdot5^4\cdot2\cdot2 = 40{,}000$ discrete states and $160{,}000$ Q-values, all initialised to 0.

**Update rule.** After every transition $(s, a, r, s')$ we apply the Q-learning update:

```math
\text{sample} = r + \gamma\,(1-d)\max_{a'} Q(\phi(s'),a'), \qquad Q(\phi(s),a) \leftarrow Q(\phi(s),a) + \alpha_t \big[\,\text{sample} - Q(\phi(s),a)\,\big].
```

Here $d = 1$ if the episode terminated and $0$ otherwise. Q-learning is **off-policy**: the target uses the greedy $\max_{a'}$ regardless of which action the exploring agent takes next, so it learns the greedy policy while following an ε-greedy one.

**Learning rate.** Each state-action pair has its own step size, which shrinks with its visit count $n(s,a)$ down to a floor $\alpha_{\min}$:

```math
\alpha_t(s,a) = \max\!\left(\alpha_{\min},\; \frac{1}{\sqrt{n(s,a)}}\right).
```

Rarely visited cells therefore learn quickly, while frequently visited cells average over many noisy samples. The noise comes from the many different continuous states that share one cell. Convergence theory for Q-learning asks for a step size that decreases over time; the floor $\alpha_{\min}$ keeps learning from stopping completely. The default is $\alpha_{\min} = 0.05$. Section 5.4 shows that $0.01$ works better.

### 2.3 Method B: Deep Q-Network (DQN)

Instead of a table, DQN represents Q with a neural network $Q_\theta(s,\cdot)$ that takes the raw 8-dimensional state and outputs one Q-value per action. This is the non-linear version of approximate Q-learning from the course: similar states get similar Q-values automatically, so experience generalises across the continuous state space and no discretisation is needed.

**Network.** A multilayer perceptron 8 → 128 → 128 → 4 with ReLU activations.

**Objective.** The network is trained to make $Q_\theta$ satisfy the Bellman equation on transitions sampled from a replay buffer $\mathcal{D}$:

```math
y = r + \gamma\,(1-d)\max_{a'} Q_{\theta^-}(s',a'), \qquad \mathcal{L}(\theta) = \mathbb{E}_{(s,a,r,s',d)\sim\mathcal{D}}\Big[\,\ell_{\text{Huber}}\big(Q_\theta(s,a) - y\big)\Big].
```

Two standard ingredients from Mnih et al. (2015) make this stable:

- **Experience replay.** Transitions are stored in a buffer of the last 100,000 steps. Every 4 environment steps we sample a random mini-batch of 64 transitions and take one gradient step. Random sampling breaks the strong correlation between consecutive steps, and each transition is reused many times.
- **Target network.** The target $y$ is computed with a separate copy $\theta^-$ of the network, so the target does not move with every gradient step. It is updated softly after every learning step: $\theta^- \leftarrow (1-\tau)\theta^- + \tau\theta$, with $\tau = 10^{-3}$.

We use the Huber (smooth L1) loss and clip gradient norms to 10, which limits the effect of very large TD errors. Large TD errors occur at crashes, where the reward is −100. The optimiser is Adam with learning rate $5\cdot10^{-4}$.

### 2.4 How the methods differ

| | Tabular Q-learning | DQN |
|---|---|---|
| Representation of Q | Table over 40,000 discretised states | Neural network on the raw continuous state |
| Generalisation | None: each cell is learned separately, and all states in one cell are treated as identical | Similar states share parameters |
| Use of each transition | One update, then discarded | Stored and reused in many mini-batch updates |
| Training episodes | 20,000 | 1,000 |

Both are model-free, off-policy, value-based methods with the same Q-learning target and the same ε-greedy exploration. The only difference is how Q is represented and updated.

### 2.5 Pseudocode (shared training loop)

```
for episode k = 1 .. N:
    s ← env.reset(seed + k)
    while not (terminated or truncated):
        a ← ε-greedy(Q, s, ε_k)
        s', r, terminated, truncated ← env.step(a)
        r_learn ← r (+ optional penalty, Section 3)
        update Q with (s, a, r_learn, s', terminated)      # table update or replay + gradient step
        s ← s'
    ε_{k+1} ← max(ε_min, ε_k · d)
    if moving average of the last 100 returns is a new best: save model
```

---

## 3. Reward and penalty design

The environment reward already contains potential-based shaping toward the pad, so **our main experiments use the original reward unchanged**. We tried two additional penalties. Both are applied **only to the reward used for learning**. Every return we report, including training curves and all evaluations, is measured with the original environment reward, so all numbers are comparable.

**(a) Landing penalty (custom reward).** The aim was a softer, more upright touchdown. Close to the ground ($y < 0.3$) we subtract a penalty for unsafe motion:

```math
R'(s,a,s') = R(s,a,s') - \Big(0.5\cdot\mathbb{1}[v_y' < -0.5] + 0.3\cdot\mathbb{1}[\lvert v_x'\rvert > 0.3] + 0.3\cdot\mathbb{1}[\lvert\theta'\rvert > 0.2]\Big)\cdot\mathbb{1}[y' < 0.3].
```

**(b) Ground-engine penalty.** This came out of our failure analysis (Section 6.3). A trained DQN often lands but keeps firing small engine pulses, so the lander never comes to rest and the episode runs until the 1,000-step limit. To discourage this we penalise any engine use while both legs are on the ground:

```math
R'(s,a,s') = R(s,a,s') - 0.3\cdot\mathbb{1}[c_L = c_R = 1 \;\wedge\; a \neq 0].
```

The value 0.3 equals the cost of one main-engine frame. Neither penalty is potential-based, so in principle they can change the optimal policy. Penalty (b) is meant to change it: it makes "switch off after touchdown" strictly better than hovering on the ground.

The effect of both penalties is measured in Sections 5.3 and 5.5.

---

## 4. Exploration

Both agents use **ε-greedy exploration**. At each step the agent takes a uniformly random action with probability ε and the greedy action $\arg\max_a Q(s,a)$ otherwise. So the greedy action has probability $1 - \varepsilon + \varepsilon/4$ and each other action $\varepsilon/4$.

ε starts at 1 (fully random) and is decayed exponentially **once per episode** down to a floor:

```math
\varepsilon_k = \max\!\left(\varepsilon_{\min},\; \varepsilon_0\, d^{\,k}\right), \qquad \varepsilon_0 = 1 .
```

| | $d$ | $\varepsilon_{\min}$ | ε reaches its floor after |
|---|---|---|---|
| Q-learning | 0.9997 | 0.05 | ≈ 10,000 episodes (half of training) |
| DQN | 0.995 | 0.01 | ≈ 920 episodes |

![ε schedules](plots/final/epsilon_schedule.png)

**Why these schedules.**

- Early in training Q is meaningless, so the agent should act randomly and visit as many state-action pairs as possible.
- Later it should mostly follow its policy, which both earns more reward and lets it practise the hard last part of the landing. A random lander rarely gets close to the pad.
- Tabular Q-learning needs to visit each of its 160,000 cells to learn about it, so it needs a much longer exploration phase than DQN, which generalises from neighbouring states. This is why its schedule is about 10 times slower.
- The floors keep a small amount of exploration until the end of training.

How fast ε decays is a design choice whose effect we measured (Section 5.2). During evaluation exploration is switched off ($\varepsilon = 0$).

---

## 5. Experiments and comparisons

### 5.1 Setup and protocol

| Hyperparameter | Tabular Q-learning | DQN |
|---|---|---|
| Discount $\gamma$ | 0.99 | 0.99 |
| Learning rate | $\max(\alpha_{\min}, 1/\sqrt{n})$, $\alpha_{\min} = 0.05$ (tuned: 0.01) | Adam, $5\cdot10^{-4}$ |
| ε schedule | 1.0 → 0.05, $d = 0.9997$ | 1.0 → 0.01, $d = 0.995$ |
| Training episodes | 20,000 | 1,000 |
| State representation | 4·4·5·5·5·5 bins + 2 leg flags | raw 8-d state |
| Network | — | 8-128-128-4 MLP, ReLU |
| Replay buffer / batch / update every | — | 100,000 / 64 / 4 steps |
| Target network | — | soft update, $\tau = 10^{-3}$ |
| Loss / gradient clipping | — | Huber / max norm 10 |
| Random seeds | 5 (0–4) | 5 (0–4) |

We chose the hyperparameters by trial and error, starting from common values for this environment, and then varied the most important design choices one at a time in the ablations below. The training budgets differ because each method was trained until its learning curve flattened (Section 6.1). Tabular Q-learning learns much more slowly per episode.

**Training.** Training episode $k$ of seed $\sigma$ starts from the environment seed $\sigma + k$. After every episode we compute the moving average of the last 100 training returns. Whenever it reaches a new maximum we save the model, so each seed keeps its **best checkpoint**. This selection uses only training returns.

**Evaluation.**

- Each seed's best checkpoint is run for **100 episodes with the greedy policy** (ε = 0).
- Ablations (Sections 5.2–5.5) are evaluated on start states from seed 100,000 + 1000·σ onward.
- We used those results to pick the tuned settings. The **final comparison (Section 6) is therefore measured on a second, separate set of start states** (seed 200,000 + 1000·σ onward) that was never used for training, model selection or tuning.
- Because the two evaluation sets differ, the same model can score slightly differently in an ablation table and in the final table. For example, DQN gets 229.5 in Section 5 and 226.2 in Section 6.
- We picked the tuned settings after running seeds 0–2 and added seeds 3 and 4 for every configuration afterwards. All tables use all 5 seeds.

**Compute.** All experiments ran on a laptop CPU (Intel Core i7-11800H, 16 GB RAM), without a GPU. With 8 training runs in parallel, one DQN run (1,000 episodes) took about 5 minutes and one Q-learning run (20,000 episodes) about 15 minutes.

**Metrics.**

- **Average return:** mean evaluation return of a seed, then mean ± std of these 5 seed means.
- **Success rate:** share of evaluation episodes with return ≥ 200.
- **Episodes to converge:** first training episode at which the 100-episode moving average of training returns reaches 200, averaged over the seeds that reached it.
- **Outcome analysis:** how each evaluation episode ends (Section 6.3).

Learning curves show the 100-episode moving average of training returns, mean ± std over seeds. These returns include exploration, so they lie below the greedy evaluation scores.

### 5.2 Exploration: ε decay rate (DQN)

| DQN ε decay $d$ | ε after 1,000 episodes | Eval return | Success rate | Episodes to converge |
|---|---|---|---|---|
| 0.99 (fast) | 0.01 | 222.5 ± 20.3 | 73.6 ± 16.8% | 586 ± 59 |
| **0.995 (default)** | 0.01 | **229.5 ± 6.2** | **81.0 ± 5.2%** | **502 ± 29** |
| 0.999 (slow) | 0.37 | 133.7 ± 88.6 | 48.6 ± 27.9% | not reached (0/5 seeds) |

![ε decay ablation](plots/ablation_epsilon/learning_curves.png)

Decaying too slowly hurts a lot, while decaying faster than the default makes a much smaller difference:

- **Slow decay (0.999).** After 1,000 episodes the agent still acts randomly 37% of the time. Its training curve has barely passed 0 and no seed converges. With exploration switched off, the evaluation results vary enormously: the seed means range from −24 to 205. The agent has not had enough exploitation within the budget to learn a reliable policy.
- **Fast decay (0.99).** The agent stops exploring after about 460 episodes. Four of the five seeds do as well as the default (229–239), but one scores only 183, probably because it settled on a worse policy before it had explored enough. On average the return is close to the default, but the result is less reliable and convergence is slower (586 vs. 502 episodes).
- **Default (0.995).** The most reliable choice for this budget: a similar or higher return with a much smaller spread between seeds.

### 5.3 Reward design: landing penalty (DQN)

| | Eval return | Success rate | Episodes to converge |
|---|---|---|---|
| DQN, original reward | 229.5 ± 6.2 | 81.0 ± 5.2% | 502 ± 29 |
| DQN + landing penalty | 230.0 ± 4.8 | 80.0 ± 4.8% | 569 ± 41 |

![Reward ablation](plots/ablation_reward/learning_curves.png)

The landing penalty makes **no measurable difference**. The return and success rate are within one standard deviation of the baseline, and convergence is slightly slower.

Our explanation: the original shaping term $\Phi$ already penalises speed and tilt everywhere, and a crash costs −100. A trained DQN rarely crashes anyway (1% of episodes), so there is little left for this penalty to fix. The outcome analysis (Section 6.3) showed that DQN's real failure is a different one, which led to penalty (b).

### 5.4 State representation: discretisation resolution (Q-learning)

| Bins per variable ($x, y, v_x, v_y, \theta, \omega$) | Discrete states | Eval return | Success rate | Episodes to converge |
|---|---|---|---|---|
| Coarse (2, 2, 3, 3, 3, 3) | 1,296 | 126.2 ± 75.6 | 42.8 ± 20.4% | not reached (0/5) |
| **Default (4, 4, 5, 5, 5, 5)** | 40,000 | **171.2 ± 17.1** | **62.6 ± 8.5%** | **11,617 ± 1,163 (5/5)** |
| Fine (6, 6, 7, 7, 7, 7) | 345,744 | 88.7 ± 16.0 | 27.2 ± 5.1% | not reached (0/5) |

![Bins ablation](plots/ablation_bins/learning_curves.png)

This is the classic trade-off of state aggregation:

- **Coarse bins** make each cell mix very different situations, for example "slightly too fast" and "far too fast". One action cannot be right for all of them. The results also vary greatly between seeds: the seed means range from −4 to 200.
- **Fine bins** could represent a better policy, but the table is 8.6 times larger. In 20,000 episodes most cells are visited only a few times, so their Q-values stay close to their initial value of 0, and the learning curve stays flat at about 90.
- **The default** is the best balance we found.

This experiment also shows the main limitation of tabular Q-learning: the resolution we can afford is limited by how much experience each cell gets.

### 5.5 Improvements from the failure analysis

The outcome analysis of the default agents (Section 6.3) suggested one change per method. Both were tested on the ablation evaluation set:

| | Eval return | Success rate | Episodes to converge |
|---|---|---|---|
| Q-learning, $\alpha_{\min} = 0.05$ | 171.2 ± 17.1 | 62.6 ± 8.5% | 11,617 ± 1,163 |
| **Q-learning, $\alpha_{\min} = 0.01$** | **207.1 ± 9.3** | **81.0 ± 3.0%** | 11,507 ± 817 |
| DQN, original reward | 229.5 ± 6.2 | 81.0 ± 5.2% | 502 ± 29 |
| **DQN + ground-engine penalty** | **247.8 ± 4.6** | **91.2 ± 3.4%** | 518 ± 60 |

![Q-learning learning-rate improvement](plots/improve_qlearning/outcomes.png)
![DQN ground-penalty improvement](plots/improve_dqn/outcomes.png)

**Q-learning, smaller learning-rate floor.** Many Q-learning failures were crashes and low-scoring landings near the ground. This is the region where many different continuous states fall into the same cell, so the sampled targets of a cell vary a lot. With $\alpha_{\min} = 0.05$ the Q-value of a frequently visited cell keeps jumping after each new sample. With $\alpha_{\min} = 0.01$ it averages over roughly 100 samples, which gives a much more stable estimate. Crashes drop from 19.6% to 11.4% and the success rate rises from 63% to 81%. This matches the theory: Q-learning converges only if the learning rate decreases over time. We call this setting **Q-learning (tuned)**.

**DQN, ground-engine penalty.** On the ablation evaluation set the penalty cuts "time limit, on the ground" episodes from 15.0% to 6.0% and raises the success rate from 81% to 91%. On the separate final evaluation set the improvement is smaller but points in the same direction (Section 6). We call this setting **DQN (tuned)**.

---

## 6. Results

### 6.1 Main comparison

All numbers below are measured on the final evaluation set, which was never used for training, model selection or tuning.

| Method | Training episodes | Eval return | Success rate (≥ 200) | Episodes to converge (MA100 ≥ 200) |
|---|---|---|---|---|
| Random | — | −182.8 ± 6.7 | 0.0 ± 0.0% | — |
| Hand-written heuristic (no learning) | — | 231.0 ± 9.9 | 87.8 ± 3.3% | — |
| Q-learning | 20,000 | 164.4 ± 20.4 | 60.2 ± 5.2% | 11,617 ± 1,163 (5/5 seeds) |
| Q-learning (tuned, $\alpha_{\min}=0.01$) | 20,000 | 202.8 ± 17.6 | 78.4 ± 6.3% | 11,507 ± 817 (5/5 seeds) |
| DQN | 1,000 | 226.2 ± 8.6 | 78.4 ± 7.0% | 502 ± 29 (5/5 seeds) |
| **DQN (tuned, ground-engine penalty)** | 1,000 | **243.4 ± 5.7** | **86.8 ± 3.5%** | 518 ± 60 (5/5 seeds) |

*Mean ± std over 5 seeds. Each seed is evaluated for 100 episodes with the greedy policy (ε = 0), using its best training checkpoint. The two baselines are not trained; they are evaluated on the same start states.*

![Learning curves](plots/final/learning_curves.png)

*Learning curves: 100-episode moving average of training returns, mean ± std over 5 seeds. The x-axis is logarithmic because the methods were trained for very different numbers of episodes.*

![Final performance](plots/final/final_returns.png)

*Evaluation returns. Small dots are single episodes, large dots are seed means, and bars are mean ± std over seeds.*

![Success rate](plots/final/success_rate.png)

**What the results show:**

- **Both methods learn.** All variants are far above the random agent: about 345–425 points higher, a gap more than 15 times larger than the variation across seeds.
- **DQN is far more sample-efficient.** It reaches a moving-average return of 200 after about 500 episodes. Tabular Q-learning needs about 11,600, roughly **23 times more episodes**, and with default settings it still ends 62 points lower.
- **Tuning closes much of the gap for Q-learning.** With a smaller learning-rate floor, tabular Q-learning reaches the same success rate as default DQN (both 78%), though with 20 times more training episodes and a lower average return (202.8 vs. 226.2).
- **The ground-engine penalty improves DQN moderately.** The return rises from 226.2 to 243.4 and the success rate from 78% to 87%. The return is higher in 4 of the 5 seeds, and the average gain (17 points) is about two to three times the spread between seeds (6–9 points). With 5 seeds this is good evidence, but not proof, that the penalty helps.
- **DQN reaches the level of the hand-written heuristic.** The heuristic scores 231.0 with 88% success. Default DQN has a similar return (226.2) but solves fewer episodes (78%); tuned DQN has a slightly higher return (243.4) and about the same success rate (87%). DQN gets there from the reward signal alone, without being told any landing rules. Tabular Q-learning stays below the heuristic, even when tuned.

### 6.2 Why DQN performs better

The difference comes from how Q is represented, since both methods use the same target and the same exploration:

1. **Generalisation.** DQN's network treats nearby states similarly. Learning that "falling fast near the ground is bad" in one place applies everywhere. Tabular Q-learning must learn each of its 40,000 cells separately, which is exactly the problem approximate Q-learning addresses.
2. **No discretisation error.** Inside one cell, the lander may be moving slowly or quite fast, but the table must choose the same action for both. DQN sees the exact state and can react precisely in the critical last metres before touchdown.
3. **Reuse of experience.** Thanks to the replay buffer, each transition takes part in many gradient updates. Q-learning uses each transition once.

The price is computation and stability: DQN needs a neural network, a replay buffer and a target network, while Q-learning is a 40-line table update whose behaviour is easy to inspect.

### 6.3 Where the agents fail

We replayed every evaluation episode and classified how it ended:

| Method | Solved (≥ 200) | Landed, return < 200 | Time limit, on the ground | Time limit, in the air | Flew out of bounds | Crashed |
|---|---|---|---|---|---|---|
| Random | 0.0% | 0.0% | 0.0% | 0.0% | 11.0% | 89.0% |
| Q-learning | 60.2% | 13.6% | 2.6% | 2.2% | 0.2% | 21.2% |
| Q-learning (tuned) | 78.4% | 5.8% | 0.8% | 0.4% | 0.4% | 14.2% |
| DQN | 78.4% | 2.4% | 16.6% | 0.2% | 0.2% | 2.2% |
| DQN (tuned) | 86.8% | 1.8% | 10.2% | 0.8% | 0.0% | 0.4% |

![How evaluation episodes end](plots/final/outcomes.png)

**The two methods fail in different ways:**

- **The random agent** crashes in almost every episode (89%) or drifts off the screen (11%).
- **Tabular Q-learning mainly crashes** (21%) or lands with a low score (14%), for example off the pad or after wasting a lot of fuel. Both failures happen near the ground, where the coarse cells cannot tell a safe descent speed from a dangerous one. The tuned learning rate cuts the crashes by about a third (to 14%) but does not remove them.
- **DQN almost never crashes** (2%). Its typical failure is different: **it lands but does not switch off.** In 17% of episodes it touches down and then keeps firing small engine pulses, so the lander never comes to rest. The +100 landing bonus is never paid and the episode is cut off after 1,000 steps. Because they lose the bonus and keep paying fuel costs, these episodes typically end with only about 100–170 points. They form the lower group of DQN returns in the final-performance plot. The `failure` video in Section 7 shows such an episode.
- **The ground-engine penalty targets exactly this failure.** On the final evaluation set the "time limit, on the ground" share falls from 16.6% to 10.2% (on the ablation set from 15.0% to 6.0%), and crashes fall from 2.2% to 0.4%. The penalty fixes some episodes, as the `fixed` video shows, but it does not solve the problem completely. A stronger penalty or more training would be the next things to try.

### 6.4 Limitations

- **Only 5 seeds per configuration.** The standard deviations are still rough estimates, and differences of the order of one standard deviation, such as fast vs. default ε decay, are not conclusive.
- **Hyperparameters were chosen by trial and error** and varied one at a time, not by a systematic search.
- **The training budgets of the two methods differ** (20,000 vs. 1,000 episodes). We compare them at the point where each has converged, not at equal experience.

### 6.5 Conclusion

We trained agents to land the `LunarLander-v3` spacecraft and compared tabular Q-learning on a discretised state space with a DQN on the raw state. On start states never used for training or tuning, DQN reaches an average return of 226.2 ± 8.6 (78% success) after 1,000 episodes, and default Q-learning reaches 164.4 ± 20.4 (60%) after 20,000, compared with −182.8 ± 6.7 for a random agent. DQN learns from far fewer episodes because its network generalises between similar states, while the table must learn every cell separately. The design choices matter as much as the method: a slow ε decay prevents DQN from converging within its budget, bins that are too coarse or too fine hurt Q-learning, and a smaller learning-rate floor raises Q-learning to 202.8 ± 17.6 (78%). DQN performs at the level of a hand-written controller, but it sometimes lands without switching off its engines. Our penalty for this raised the result to 243.4 ± 5.7 (87%) and made the failure rarer, but did not remove it.

---

## 7. Videos

All clips show `LunarLander-v3` with the original reward.

**Learning progress of DQN: early, middle and final.**

| Stage | Training | Return | What happens |
|---|---|---|---|
| Early | 100 episodes | −168 | The lander cannot control its descent and drifts off the top of the screen. |
| Middle | 500 episodes | 95 | It lands, but at the edge of the pad and tilted. |
| Final | 1,000 episodes | 273 | A fast, centred, upright landing between the flags. |

**Early (100 episodes):**

https://github.com/user-attachments/assets/b5c0a263-e928-4341-aaca-34a00a3feef7

**Middle (500 episodes):**

https://github.com/user-attachments/assets/e138d8a7-4177-4557-b56b-bc7e02ae2a7c

**Final (1,000 episodes):**

https://github.com/user-attachments/assets/5fdf3060-3e29-4d8c-9f6d-3672c12cb875

**Learning progress of tabular Q-learning (tuned, $\alpha_{\min} = 0.01$): early, middle and final.** These clips use the same start state as the DQN clips above.

| Stage | Training | Return | What happens |
|---|---|---|---|
| Early | 2,000 episodes | −45 | It descends towards the pad but drifts to the right and crashes on the slope next to it. |
| Middle | 10,000 episodes | 269 | A clean, upright landing between the flags. |
| Final | 20,000 episodes | 223 | It lands and comes to rest, but at the right edge of the pad and slightly tilted. |

On this start state the middle agent scores higher than the final one. A single episode is not a measure of quality: Q-learning's training curve keeps fluctuating after about 10,000 episodes, and the evaluation in Section 6 uses the best checkpoint of each seed, not the last one.

**Q-learning, early (2,000 episodes):**

https://github.com/user-attachments/assets/48d5b9dc-e2e0-41c6-bbd6-7b83a60958f7

**Q-learning, middle (10,000 episodes):**

https://github.com/user-attachments/assets/351c4fdf-69f9-4682-8855-314ab857879b

**Q-learning, final (20,000 episodes):**

https://github.com/user-attachments/assets/a4d28c89-d09e-4ffd-a33d-99c760dd9eef

**Failure and fix (DQN).** Both clips use the same start state.

| Clip | Agent | Return | What happens |
|---|---|---|---|
| Failure | Trained DQN | 161 | It lands on the pad but keeps firing its engines until the time limit, so it never earns the landing bonus. |
| Fixed | DQN + ground-engine penalty | 268 | Same start: it lands and switches off. |

**Failure:**

https://github.com/user-attachments/assets/b1b7a25e-96f8-4267-9ba2-fe6f50e5516b

**Fixed:**

https://github.com/user-attachments/assets/1f938d72-9018-47ba-a4b6-c20bf91f2b00


The video files are also in [`videos/`](videos/).

---

## 8. How to run

### Installation

The project uses Python 3.13 and is managed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/daayjuka/LunarLanderAI.git
cd LunarLanderAI
uv sync
```

### Train and watch a single agent

```bash
uv run main.py --agent qlearning --mode train --episodes 20000   # saves model/qlearning.npy
uv run main.py --agent qlearning --mode eval --render
uv run main.py --agent dqn --mode train            # saves model/dqn.pt
uv run main.py --agent dqn --mode eval --render
uv run main.py --agent random --mode eval --render
```

### Reproduce the results

Each command below trains one configuration with seeds 0 to 4, evaluates the best checkpoint of each seed on 100 greedy episodes and writes the results to `results/<name>/`.

Main comparison:

```bash
uv run experiments.py --agent random --seeds 0 1 2 3 4
uv run experiments.py --agent qlearning --seeds 0 1 2 3 4 --episodes 20000
uv run experiments.py --agent dqn --seeds 0 1 2 3 4 --episodes 1000
uv run heuristic_baseline.py --seeds 0 1 2 3 4          # hand-written baseline, final start states
uv run plot.py --log-x                              # plots/main/
```

Ablations (Section 5):

```bash
# DQN: ε decay rate
uv run experiments.py --agent dqn --seeds 0 1 2 3 4 --name dqn_eps0.99 --set epsilon_decay=0.99
uv run experiments.py --agent dqn --seeds 0 1 2 3 4 --name dqn_eps0.999 --set epsilon_decay=0.999
# DQN: landing penalty
uv run experiments.py --agent dqn --seeds 0 1 2 3 4 --name dqn_penalty --custom-reward
# Q-learning: number of bins
uv run experiments.py --agent qlearning --seeds 0 1 2 3 4 --episodes 20000 --name qlearning_coarse --set "bins=(2,2,3,3,3,3)"
uv run experiments.py --agent qlearning --seeds 0 1 2 3 4 --episodes 20000 --name qlearning_fine --set "bins=(6,6,7,7,7,7)"
# Improvements from the failure analysis
uv run experiments.py --agent dqn --seeds 0 1 2 3 4 --name dqn_ground --ground-penalty
uv run experiments.py --agent qlearning --seeds 0 1 2 3 4 --episodes 20000 --name qlearning_alpha0.01 --set alpha=0.01
```

Final comparison on unseen start states, with the outcome analysis (Section 6):

```bash
uv run analyze_failures.py --fresh --runs random qlearning qlearning_alpha0.01 dqn dqn_ground --prefix final --labels qlearning_alpha0.01="Q-learning (tuned)" dqn="DQN" dqn_ground="DQN (tuned)"
uv run plot.py --fresh --log-x --runs random qlearning qlearning_alpha0.01 dqn dqn_ground --prefix final --labels qlearning_alpha0.01="Q-learning (tuned)" dqn="DQN" dqn_ground="DQN (tuned)"
```

`analyze_failures.py` replays the saved models, so it must be run on the machine where the experiments were trained. The trained models are not stored in the repository. The raw results (`results/*/seed*.npz`) and all figures (`plots/`) are included.

### Record videos

```bash
uv run main.py --agent dqn --mode train --episodes 1000 --seed 0 --checkpoints --model dqn_video.pt
uv run record_video.py --model dqn_video_early.pt --seed 1001     # also _middle.pt and _final.pt

uv run main.py --agent qlearning --mode train --episodes 20000 --seed 0 --checkpoints --model qlearning_video.npy
uv run record_video.py --agent qlearning --model qlearning_video_early.npy --seed 1001     # also _middle.npy and _final.npy
```

The Q-learning clips above were recorded with $\alpha_{\min} = 0.01$. `main.py` uses the default of 0.05, so to reproduce them change the default `alpha` in `agents/qlearning_agent.py` to 0.01 first.

---

## References

- M. Towers et al. *Gymnasium: A Standard Interface for Reinforcement Learning Environments.* 2024. [LunarLander-v3 documentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/).
- R. S. Sutton and A. G. Barto. *Reinforcement Learning: An Introduction*, 2nd ed. MIT Press, 2018.
- S. Russell and P. Norvig. *Artificial Intelligence: A Modern Approach*, 4th ed. Pearson, 2020. Chapters 17 and 22.
- C. J. C. H. Watkins and P. Dayan. Q-learning. *Machine Learning*, 8:279–292, 1992.
- V. Mnih et al. Human-level control through deep reinforcement learning. *Nature*, 518:529–533, 2015.
- A. Y. Ng, D. Harada and S. Russell. Policy invariance under reward transformations: theory and application to reward shaping. *ICML*, 1999.

---

## Appendix A: Team contributions

| Member | Contribution |
|---|---|
| Emre Balmumcu | Project setup; random, tabular Q-learning and DQN agents; training, evaluation, multi-seed experiment and plotting scripts; ground-engine penalty and failure analysis; final experiments, ablations. |
| Kaan Develioğlu | Landing penalty (custom reward); early, middle and final training checkpoints; video recording script; extensions to the multi-seed experiment and plotting scripts, including the success rate plot. |
| Ceyda Alkan | Project report (README): problem formulation, mathematical description of the methods, presentation and discussion of the results; DQN videos in the report. |

## Appendix B: AI use declaration

| | |
|---|---|
| **AI tool(s) used** | Claude Code (Anthropic) |
| **Purpose of use** | Research; debugging; help with writing code, including the DQN agent and the experiment, plotting and failure-analysis scripts; running the experiments and interpreting their results; English grammar correction. |
| **Review and responsibility** | We declare that we have reviewed the content generated by artificial intelligence, made the necessary revisions, and are responsible for the accuracy and academic integrity of the submitted work. |
| **Students' full names** | Emre Balmumcu, Kaan Develioğlu, Ceyda Alkan |
| **Date and signatures** | 25 December 2026 |
