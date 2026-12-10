# HW7 submission — Blackjack

## AI-use declaration

I used Claude (Anthropic) for most of this homework: it worked out the Part A counts and the
Part B paper calculations, wrote the Python code (`src/learners.py`, `src/paper_replay.py`,
`src/simulate.py`), ran the experiments and drafted the explanations in this file. I copied the
paper work by hand (photos in `paper/`), checked it against the replay output, and pushed the
repository to my fork.

## Setup and reproduction

Python 3.13, `gymnasium==1.4.0`, `numpy==2.5.5`, `matplotlib==3.11.2` (full list in
`requirements.txt`). No GPU or API key needed.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/paper_replay.py           # Part C: fixed-history replay -> outputs/paper-replay/
python src/simulate.py               # Part D: fixed-policy evaluation, Q-learning training,
                                     #         frozen evaluation and plots (~30 s)
```

Everything is seeded, so re-running reproduces the same files.

## The game as an MDP

- **State (observation):** (player sum, dealer showing card, usable ace). The dealer's hidden card
  is not part of the observation.
- **Actions:** 0 = stick, 1 = hit.
- **Rewards:** +1 win, −1 loss, 0 draw at the end; 0 for every non-final hit.
- **Termination:** after sticking (the dealer plays to ≥ 17 and the game is scored) or after a hit
  that busts. The learners see the terminal marker `END` with value 0.
- **Usable ace:** a soft hand (ace counted as 11) cannot bust on the next hit — the ace drops to 1
  instead — while a hard hand with the same sum can. So the same sum has different transition
  probabilities and a different best action; without the flag the state would not be Markov.

Settings: γ = 1, α = 0.1, tables start at 0, fixed policy "hit below 20, stick at 20/21".

## Part A — Count states and actions

Paper answers: [`paper/paper_calculations.md`](paper/paper_calculations.md) (typed copy, committed
before any code) and the handwritten photos in `paper/`.

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in example | Hidden information |
|---|---|---|---|---|---|---|
| Blackjack | (sum 12–21, dealer 1–10, ace) | 10 · 10 · 2 = 200 (Q: 400) | exact for restricted observations; part of full state | 2 labels: stick/hit | 2 | dealer's hidden card |
| Durak | own hand; opponent hand | C(36,6) = 1,947,792; C(29,6) = 475,020 | exact components only | 38 labels (36 cards + pick up + end attack) | opening 6; defense 4 (A♣, 7♥, Q♥, pick up) | opponent hand, stock order |
| Tic-tac-toe | 9 squares ∈ {., X, O} | 3⁹ = 19,683 (5,478 reachable) | upper bound | 9 squares | 5 (X to move) | none |
| Nim | (p1, p2, p3) + player | 3·4·5 = 60; ×2 = 120 | encoding count | (pile, number removed) | 9 at (2,3,4); 3 at (0,1,2); 0 at (0,0,0) | none |

Durak would need by far the largest Q-table (huge hidden state, many actions). The number of
action labels is fixed by the representation, but how many are legal depends on the position.

## Part B — Paper calculations

Typed working: [`paper/paper_calculations.md`](paper/paper_calculations.md). Photos of the
handwritten pages: `paper/` (added after the typed copy).

| Method | A | B | C | D | E |
|---|---|---|---|---|---|
| Model-based V1 = V2 | −0.3333 | 0 | 0 | 0 | 0 |
| Monte Carlo (n) | −0.3333 (3) | 0 (2) | 0 (1) | 0 (1) | 0 (1) |
| TD(0) after pass 1 / 2 | −0.08 / −0.14003 | −0.01 / −0.0181 | 0 | 0 | 0 |
| Q-learning after pass 2 (stick, hit) | 0*, −0.13922 | −0.0181, 0* | 0*, 0 | 0*, 0 | 0, 0* |

\* untried, still at the initial 0. Greedy: A stick, B hit, C/D/E ties — driven by untried zeros,
not by evidence (hitting at 20 is obviously bad). The tables differ because model-based and Monte
Carlo use all data at full weight, while TD/Q move only 10 % per update after two passes, and
Q-learning maximises over actions instead of following the fixed policy.

## Part C — Reproduce the calculations

One command: `python src/paper_replay.py`. Full output with every count, sweep and update:
[`outputs/paper-replay/replay.txt`](outputs/paper-replay/replay.txt); full 52-row comparison:
[`outputs/paper-replay/comparison.md`](outputs/paper-replay/comparison.md).

| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| Model-based | A | V1, V2 | −0.3333 (−1/3) | −0.3333333333 | 0 | exact |
| Model-based | B–E | V1, V2 | 0 | 0 | 0 | exact |
| Monte Carlo | A | average (n = 3) | −0.3333 | −0.3333333333 | 0 | exact |
| Monte Carlo | B | average (n = 2) | 0 | 0 | 0 | exact |
| TD(0) | A | pass 1, update 7 | −0.08 | −0.08 | 0 | exact |
| TD(0) | A | pass 2, update 9 | −0.073 | −0.073 | −1.4e-17 | float rounding |
| TD(0) | B | pass 2, update 10 | 0.091 | 0.091 | 0 | exact |
| TD(0) | A | pass 2, update 15 | −0.14003 | −0.14003 | −2.8e-17 | float rounding |
| TD(0) | B | pass 2, update 16 | −0.0181 | −0.0181 | −3.5e-18 | float rounding |
| Q-learning | (A, hit) | pass 2, update 9 | −0.072 | −0.072 | −1.4e-17 | float rounding; max picks untried Q(B,hit) = 0 |
| Q-learning | (A, hit) | pass 2, update 15 | −0.13922 | −0.13922 | 0 | exact |
| Q-learning | (B, stick) | pass 2, update 16 | −0.0181 | −0.0181 | −3.5e-18 | float rounding |

Largest difference over all 52 compared values: 2.8e-17 (floating-point rounding only). No paper
values needed correcting.

## Part D — Simulated games

Overview with all tables: [`outputs/summary.md`](outputs/summary.md).

### Fixed-policy value estimates

- Logs (one row per transition, with seed, game, step, observation, action, reward, next
  observation, terminal flag and the learner's `END`): `outputs/fixed-policy/games_seed{11,22,33}.csv`.
- Value tables by player sum × dealer card, **separately for usable / no usable ace**, with visit
  counts, after 100, 1,000 and 10,000 games: `outputs/fixed-policy/estimates_seed{11,22,33}.md`
  (CSV: `values_seed*_*.csv`).
- No cut-offs in any run. 280 distinct observations (sums 4–21) were visited per seed. Model-based
  evaluation converged in every checkpoint (≤ 12 sweeps, final change < 1e-6).

**Missing information.** Because the policy is fixed, each state is only ever tried with one action:
(s, stick) for sums 20–21 and (s, hit) below 20 — the other action is *never observed* and has no
model or estimate. Model-based evaluation only needs the policy's action, and every nonterminal
successor in a complete game is itself acted on, so no state lacked its policy pair and no value
depended on a missing successor (the code tracks both and would mark them `missing`). States never
visited are shown as `—`; at 100 games most of the 280 states are still `—`, at 10,000 all are
visited. Initialised zeros are never reported as estimates.

Selected states (seed 11; all seeds in [`outputs/fixed-policy/comparison.md`](outputs/fixed-policy/comparison.md)):

| State (sum, dealer, ace) | Visits @ 10k | Model-based 100 / 1k / 10k | Monte Carlo 100 / 1k / 10k | TD(0) 100 / 1k / 10k |
| --- | --- | --- | --- | --- |
| (20, 10, no) — frequent | 606 | +0.333 / +0.467 / +0.416 | +0.333 / +0.467 / +0.416 | +0.173 / +0.511 / +0.439 |
| (16, 10, no) — frequent | 412 | −0.726 / −0.772 / −0.634 | −0.333 / −0.781 / −0.646 | −0.192 / −0.686 / −0.706 |
| (13, 10, no) — frequent | 359 | −0.411 / −0.378 / −0.576 | −0.750 / −0.464 / −0.610 | −0.092 / −0.444 / −0.756 |
| (21, A, yes) — rare | 50 | +1.000 / +0.333 / +0.540 | +1.000 / +0.333 / +0.540 | +0.100 / +0.125 / +0.418 |
| (18, A, yes) — rare | 14 | — / −0.656 / −0.702 | — / −0.500 / −0.643 | — / −0.043 / −0.470 |
| (12, 2, yes) — very rare | 4 | — / −0.570 / −0.539 | — / +1.000 / +0.000 | — / −0.003 / −0.075 |

- **Frequently visited states** converge: by 10,000 games the three methods agree within a few
  hundredths. For sticking states (20, 21) model-based and Monte Carlo are identical — the model's
  mean reward for (s, stick, END) *is* the sample average.
- **Rare states** disagree. Monte Carlo averages only that state's own few returns (e.g. +1.000 then
  0 from 1–4 visits). Model-based combines the state's few transitions with the much better
  estimated values of its successors, so it is more stable with little data. TD(0) with α = 0.1 needs
  many visits to move far from its zero start, so rare states stay close to 0.
- TD(0) keeps a recency-weighted average (constant α), so even at 10k games it is noisier than the
  two averaging methods (e.g. seed 22 (20, 10, no): TD +0.094 vs +0.417).

### Q-learning and baseline evaluation

Training: 50,000 games per seed, α = 0.1, γ = 1, ε = 0.2 (uniform random exploration) and ε = 0;
greedy ties broken by a seeded generator. Evaluation: frozen greedy table (no exploration, no
updates), 10,000 games, evaluation env restarted with the same seed for each policy.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | baseline hit<20 | 1011 | 2962 | 6462 | 576 | 0 | −0.3500 |
| 11 | Q-learning ε = 0.2 | 1011 | 4204 | 4894 | 902 | 0 | −0.0690 |
| 11 | Q-learning ε = 0 | 1011 | 4102 | 4900 | 998 | 0 | −0.0798 |
| 22 | baseline hit<20 | 1022 | 2935 | 6481 | 584 | 0 | −0.3546 |
| 22 | Q-learning ε = 0.2 | 1022 | 4209 | 4847 | 944 | 0 | −0.0638 |
| 22 | Q-learning ε = 0 | 1022 | 4161 | 4909 | 930 | 0 | −0.0748 |
| 33 | baseline hit<20 | 1033 | 2950 | 6496 | 554 | 0 | −0.3546 |
| 33 | Q-learning ε = 0.2 | 1033 | 4178 | 4941 | 881 | 0 | −0.0763 |
| 33 | Q-learning ε = 0 | 1033 | 4227 | 4877 | 896 | 0 | −0.0650 |

No cut-offs (100-action limit) in training or evaluation; no games were excluded.

### Plots and learned policies

- Training curves (mean reward per 1,000 training games, with frozen-evaluation and baseline lines):
  [`outputs/plots/q_learning_training.png`](outputs/plots/q_learning_training.png)
- Greedy hit/stick tables and state-action visit counts, separate for usable / no usable ace:
  `outputs/q-learning/policy_eps{0.2,0.0}_seed{11,22,33}.md`
- Q-values and visit counts: `outputs/q-learning/q_eps*_seed*.csv`

![training curves](outputs/plots/q_learning_training.png)

Coverage of the 400 (state, action) pairs with sums 12–21:

| Run | Never-visited pairs | Pairs with < 10 visits | Odd greedy actions |
|---|---|---|---|
| ε = 0.2, seeds 11 / 22 / 33 | 1 / 0 / 0 | 33 / 41 / 38 | none at 20–21 |
| ε = 0, seeds 11 / 22 / 33 | 15 / 20 / 21 | 88 / 77 / 86 | hit at soft 21 or soft 20 in every seed |

### Explain your results

- **What each method learns.** Model-based learning learns a model (T̂, R̂) and then computes
  state values for the supplied policy. Monte Carlo and TD(0) learn state values V(s) directly from
  experience, also for the supplied policy — they are *prediction* (policy evaluation) and never
  choose actions. Q-learning learns action values Q(s, a) and acts greedily on them — it is
  *control*.
- **Terminal transitions.** The successor value of `END` is 0, so a terminal update's target is just
  the final reward (±1/0). Gymnasium still returns an observation at the end; we replace it with
  `END` so no terminal observation gets a value bootstrapped from it.
- **Usable aces.** Learned policies hit much longer with a usable ace (e.g. for seed 11, ε = 0.2,
  soft 17–18 are mostly hits, while hard 18 is always stick and hard 17 sticks against dealer 2–6),
  because a soft hand cannot bust on one card. Soft states are
  visited far less often, so their estimates are noisier.
- **Exploration and coverage.** With ε = 0.2 almost every pair is tried, but 20 % of training moves
  are random, so the *training* curve stays around −0.15 even though the frozen greedy policy scores
  about −0.07. With ε = 0, untried actions keep Q = 0, which looks better than many negative tried
  values, so the agent still tries some actions — but 15–21 pairs are never visited and some greedy
  choices are clearly wrong (hitting on soft 21). Coverage, not training reward, is what exploration
  buys.
- **Variation across seeds.** Evaluation results differ by about ±0.01 across seeds and the two
  ε values overlap (ε = 0.2 better for seeds 11 and 22, ε = 0 better for seed 33), which is within
  the noise of 10,000 games (standard error ≈ 0.01).
- **Did Q-learning improve on the baseline?** Yes, in all six runs: about −0.06 to −0.08 per game
  versus −0.35 for "hit below 20" with the same evaluation seeds. The baseline is weak because it
  keeps hitting on 17–19 and busts very often. The learned policies are still not perfect — some
  rarely visited states have wrong actions — and finite training does not guarantee improvement in
  general.
