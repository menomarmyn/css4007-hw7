# HW7 — Paper work (typed copy of the handwritten pages)

> Copy these pages by hand, photograph them and save the photos in `paper/` (e.g.
> `paper/scan_1.jpg`, `paper/scan_2.jpg`, …). This file was committed before any learning code.

## 0. Blackjack as an MDP (in my own words)

- **State / observation:** `(player sum, dealer showing card, usable ace)`. The player sum is the
  best total of my cards; the dealer card is 1 (ace) … 10; usable ace = I hold an ace that is
  currently counted as 11 without busting.
- **Actions:** 0 = stick (stop, let the dealer play), 1 = hit (take a card).
- **Rewards:** +1 win, −1 loss, 0 draw, given only at the end; every non-final hit gives 0.
- **Termination:** the game ends when I stick (dealer then plays to ≥ 17 and the result is
  decided) or when I hit and go over 21 (bust, −1). After the end there is the terminal marker
  `END` with value 0.
- **Why the usable-ace flag is needed:** two hands with the same sum behave differently. With a
  usable ace (e.g. A+6 = soft 17) a hit can never bust — if the new card would take me over 21 the
  ace drops from 11 to 1. Without one (10+7 = hard 17) a big card busts me. The transition
  probabilities and the best action depend on it, so without the flag the state would not be
  Markov.

Discount γ = 1, learning rate α = 0.1, all tables start at 0. Fixed policy: hit below 20, stick at
20 or 21.

---

## Part A — How many states and actions?

### A1. Blackjack

| | |
|---|---|
| Full game state | player's cards (their sum + whether an ace is usable), dealer's showing card **and hidden card**, whose turn (player deciding / dealer drawing / finished). Cards are drawn with replacement, so there is no deck to remember. |
| Player's observation | (player sum, dealer showing, usable ace) — the hidden card is not observed. |
| Action labels | 2: stick, hit |
| Legal now | both actions in every decision observation (0 at `END`) |

- Observation entries: player sums 12–21 → **10**, dealer showing 1–10 → **10**, usable ace yes/no
  → **2**. Total **10 × 10 × 2 = 200** observations — *exact for this restricted representation*.
- Action labels: **2**. Q-table entries: **200 × 2 = 400** — *exact for this representation*.
- This does **not** include sums 4–11 (decisions are trivial there: you can never bust by hitting, and
  Gymnasium can still produce them), nor the terminal marker `END`, nor the dealer's hidden card or
  whose turn it is. So 200 is a **count of only part of the state space**, not of the whole
  environment (Gymnasium's observation space itself has 32 × 11 × 2 = 704 encodings, most unused).
- Same observation, different hidden reality, e.g. observation (18, 6, no):
  1. I hold 10 + 8, the dealer's hidden card is 10 (dealer has 16 → must hit, likely busts);
  2. I hold 9 + 9, the dealer's hidden card is 5 (dealer has 11 → strong).
  The learner should not get the hidden card because a real player cannot see it: a policy that
  uses it could not be played, and it would turn a partially observed game into a different
  (easier) problem. We want values for the information we actually have.

### A2. Durak (2 players, 36 cards, no transfers)

- **Unordered six-card hands:** C(36, 6) = 36! / (6! · 30!) = **1,947,792** — *exact count of
  hands*. Order is ignored because the same six cards held in any order are the same hand.
  A hand alone is **not** a game state: it says nothing about the trump, the opponent's cards, the
  stock, the table, discards, phase or turn.
- **Candidate opponent hands:** I know my 6 cards + the exposed trump card → 7 known cards, 36 − 7
  = 29 unknown. The opponent holds 6 of them: C(29, 6) = **475,020** — *exact count of consistent
  opponent hands, only part of the hidden state*. The remaining 23 unknown cards form the stock
  (with the trump card at the bottom); their **order** decides future draws, so each opponent hand
  can be combined with up to 23! different stock orders. The full hidden state is far larger.
- **Opening on an empty table:** any of my 6 distinct cards → **6** legal opening actions.
- **Concrete defense** (trumps ♥, attack 10♣, hand 6♣ 9♣ A♣ 7♥ Q♥ 8♠):
  - 6♣, 9♣ — same suit but lower → illegal; 8♠ — different non-trump suit → illegal
  - **A♣** — higher club → legal
  - **7♥**, **Q♥** — trumps beat a non-trump attack → legal
  - **pick up** → legal
  - Total **4 legal actions** (3 cards + pick up).
- **Action labels:** 36 cards + pick up + end attack = **38 labels**; only a few are legal in a
  given position.
- **Full simulator state:** both hands, trump suit/card, stock order, discard pile, the cards on the
  table as attack/defense pairs, phase (attacking/defending/drawing), whose turn, who attacks next.
  **Observation:** my hand, the trump card (while visible), the table, the discards I have seen
  (and so the number of cards in the stock and in the opponent's hand). Yes — the same visible
  table can hide many different opponent hands and stock orders, which lead to different futures.
- No single number for all reachable Durak states is claimed.

### A3. Tic-tac-toe

- **Board encodings:** 9 squares × 3 values → 3⁹ = **19,683** — *upper bound / encoding count*.
- Not the number of legal positions (exactly **5,478** are reachable, counted by search). Reasons:
  1. move counts must satisfy #X = #O or #X = #O + 1 (e.g. a board with 5 O's and no X is impossible);
  2. play stops at the first win, so boards with two winning lines for both players, or a win
     followed by more moves, are unreachable.
- **Action labels:** 9 (one per square).
- Example position:
  ```
  X O X
  . O .
  . . .
  ```
  X = 2, O = 2 → equal counts → **X to move**. Empty squares (row, col): (2,1), (2,3), (3,1),
  (3,2), (3,3) → **5 legal placements**. Nobody has won yet.
- In a legal game the board **does** determine the turn (equal counts → X, one more X → O), so
  multiplying 19,683 by 2 counts encodings, not legal states — half of those pairs contradict the
  board.

### A4. Nim with labeled piles (2, 3, 4)

- **Pile configurations:** pile 1: 0–2 (3 values), pile 2: 0–3 (4), pile 3: 0–4 (5) → 3 · 4 · 5 =
  **60**. With player to move: 60 × 2 = **120 encodings** — *encoding count*: not every
  (configuration, player) pair is reachable from (2,3,4) with a fixed starting player (e.g. parity
  of moves made restricts which player can face a given configuration).
- **Actions (pile, number removed):**
  - (2,3,4): (1,1) (1,2) (2,1) (2,2) (2,3) (3,1) (3,2) (3,3) (3,4) → 2 + 3 + 4 = **9**
  - (0,1,2): (2,1) (3,1) (3,2) → **3**
  - (0,0,0): terminal → **0**
- "Choose a pile" alone is incomplete: the number of stones removed changes the next state.
  With unlabeled piles we would count multisets instead of ordered triples (e.g. (2,3,4) and (4,3,2)
  become one state) — fewer states, and moves that lead to the same multiset merge.

### Comparison

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in example | Hidden information |
|---|---|---|---|---|---|---|
| Blackjack | (sum 12–21, dealer 1–10, ace) | 10 · 10 · 2 = 200 (Q: 400) | exact for restricted observations; part of full state | 2 labels: stick/hit | 2 | dealer's hidden card |
| Durak | own hand; opponent hand | C(36,6) = 1,947,792; C(29,6) = 475,020 | exact components only | 38 labels (36 cards + pick up + end attack) | opening 6; defense 4 | opponent hand, stock order |
| Tic-tac-toe | 9 squares ∈ {., X, O} | 3⁹ = 19,683 (5,478 reachable) | upper bound | 9 squares | 5 | none |
| Nim | (p1, p2, p3) + player | 3·4·5 = 60; ×2 = 120 | encoding count | (pile, number removed) | 9 / 3 / 0 | none |

Durak would need an especially large Q-table (huge hidden state, many actions); tic-tac-toe is
moderate, Blackjack and Nim are small. The number of action labels is fixed by the
representation, while legal actions depend on the position (e.g. Durak: 38 labels, 4 legal in the
defense example; Nim: 0 legal at the terminal position).

---

## Part B — All four methods on paper

States: A = (18,6,no), B = (20,6,no), C = (17,6,yes), D = (17,6,no), E = (21,6,no).
Fixed policy: A hit, B stick, C hit, D hit, E stick.

### B1. Model-based learning

Counts per observed (state, action):

| (s, a) | N | outcomes |
|---|---|---|
| (A, hit) | 3 | → B twice (r 0, 0), → END once (r −1) |
| (B, stick) | 2 | → END twice (r +1, −1) |
| (C, hit) | 1 | → D (r 0) |
| (D, hit) | 1 | → E (r 0) |
| (E, stick) | 1 | → END (r 0) |

Learned model T̂(s,a,s') = N(s,a,s') / N(s,a), R̂ = mean reward of that triple:

| (s, a, s') | T̂ | R̂ |
|---|---|---|
| (A, hit, B) | 2/3 | (0 + 0)/2 = 0 |
| (A, hit, END) | 1/3 | −1 |
| (B, stick, END) | 2/2 = 1 | (+1 − 1)/2 = 0 |
| (C, hit, D) | 1 | 0 |
| (D, hit, E) | 1 | 0 |
| (E, stick, END) | 1 | 0 |

Unobserved pairs: (A, stick), (B, hit), (C, stick), (D, stick), (E, hit) — no model, not needed
for the fixed policy.

Policy evaluation `V_{k+1}(s) = Σ_s' T̂(s,π(s),s') [R̂ + 1 · V_k(s')]`, V0 = 0, V(END) = 0:

Sweep 1:
- A: 2/3 · (0 + V0(B)=0) + 1/3 · (−1 + 0) = **−1/3 ≈ −0.3333**
- B: 1 · (0 + 0) = **0**
- C: 1 · (0 + V0(D)=0) = **0**
- D: 1 · (0 + V0(E)=0) = **0**
- E: 1 · (0 + 0) = **0**

Sweep 2 (uses V1 only):
- A: 2/3 · (0 + V1(B)=0) + 1/3 · (−1 + 0) = **−0.3333**
- B: 0 + 0 = **0**;  C: 0 + V1(D) = **0**;  D: 0 + V1(E) = **0**;  E: **0**

| | A | B | C | D | E |
|---|---|---|---|---|---|
| V1 | −0.3333 | 0 | 0 | 0 | 0 |
| V2 | −0.3333 | 0 | 0 | 0 | 0 |

Sample probabilities need not match the real game: with only 3 hits from A we saw "draw a 2"
twice and "bust" once; really, from hard 18 a hit busts with probability 10/13 (any card 4–9 or a
ten-valued card) and gives exactly 20 only with probability 1/13 (a 2).

### B2. Direct evaluation (every-visit Monte Carlo, γ = 1)

Return G_t = sum of rewards from that visit to the end of the game:

| Game | Visit | Rewards after it | Return |
|---|---|---|---|
| 1 | A | 0 + 1 | +1 |
| 1 | B | +1 | +1 |
| 2 | A | −1 | −1 |
| 3 | C | 0 + 0 + 0 | 0 |
| 3 | D | 0 + 0 | 0 |
| 3 | E | 0 | 0 |
| 4 | A | 0 − 1 | −1 |
| 4 | B | −1 | −1 |

| State | Returns | N | V = average |
|---|---|---|---|
| A | +1, −1, −1 | 3 | −1/3 ≈ −0.3333 |
| B | +1, −1 | 2 | 0 |
| C | 0 | 1 | 0 |
| D | 0 | 1 | 0 |
| E | 0 | 1 | 0 |

### B3. TD(0), α = 0.1, γ = 1

`V(s) ← V(s) + 0.1 · [r + V(s') − V(s)]`, target = r + V(s'), V(END) = 0.

**Pass 1**

| # | Game | s → s' | old V(s) | r | V(s') | target | new V(s) |
|---|---|---|---|---|---|---|---|
| 1 | 1 | A → B | 0 | 0 | 0 | 0 | 0 + 0.1(0 − 0) = **0** |
| 2 | 1 | B → END | 0 | +1 | 0 | 1 | 0 + 0.1(1 − 0) = **0.1** |
| 3 | 2 | A → END | 0 | −1 | 0 | −1 | 0 + 0.1(−1 − 0) = **−0.1** |
| 4 | 3 | C → D | 0 | 0 | 0 | 0 | **0** |
| 5 | 3 | D → E | 0 | 0 | 0 | 0 | **0** |
| 6 | 3 | E → END | 0 | 0 | 0 | 0 | **0** |
| 7 | 4 | A → B | −0.1 | 0 | 0.1 | 0.1 | −0.1 + 0.1(0.1 + 0.1) = **−0.08** |
| 8 | 4 | B → END | 0.1 | −1 | 0 | −1 | 0.1 + 0.1(−1 − 0.1) = **−0.01** |

After pass 1: A = −0.08, B = −0.01, C = D = E = 0.

**Pass 2**

| # | Game | s → s' | old V(s) | r | V(s') | target | new V(s) |
|---|---|---|---|---|---|---|---|
| 9 | 1 | A → B | −0.08 | 0 | −0.01 | −0.01 | −0.08 + 0.1(−0.01 + 0.08) = **−0.073** |
| 10 | 1 | B → END | −0.01 | +1 | 0 | 1 | −0.01 + 0.1(1.01) = **0.091** |
| 11 | 2 | A → END | −0.073 | −1 | 0 | −1 | −0.073 + 0.1(−0.927) = **−0.1657** |
| 12 | 3 | C → D | 0 | 0 | 0 | 0 | **0** |
| 13 | 3 | D → E | 0 | 0 | 0 | 0 | **0** |
| 14 | 3 | E → END | 0 | 0 | 0 | 0 | **0** |
| 15 | 4 | A → B | −0.1657 | 0 | 0.091 | 0.091 | −0.1657 + 0.1(0.2567) = **−0.14003** |
| 16 | 4 | B → END | 0.091 | −1 | 0 | −1 | 0.091 + 0.1(−1.091) = **−0.0181** |

| | A | B | C | D | E |
|---|---|---|---|---|---|
| after pass 1 | −0.08 | −0.01 | 0 | 0 | 0 |
| after pass 2 | −0.14003 | −0.0181 | 0 | 0 | 0 |

### B4. Q-learning, α = 0.1, γ = 1 (fresh zero table)

`Q(s,a) ← Q(s,a) + 0.1 · [r + max_a' Q(s',a') − Q(s,a)]`, max over **stick and hit**, END → 0.

**Pass 1**

| # | Game | (s, a) → s' | old Q | r | max Q(s',·) | target | new Q |
|---|---|---|---|---|---|---|---|
| 1 | 1 | (A, hit) → B | 0 | 0 | max(0, 0) = 0 | 0 | **0** |
| 2 | 1 | (B, stick) → END | 0 | +1 | 0 | 1 | **0.1** |
| 3 | 2 | (A, hit) → END | 0 | −1 | 0 | −1 | **−0.1** |
| 4 | 3 | (C, hit) → D | 0 | 0 | max(0, 0) = 0 | 0 | **0** |
| 5 | 3 | (D, hit) → E | 0 | 0 | max(0, 0) = 0 | 0 | **0** |
| 6 | 3 | (E, stick) → END | 0 | 0 | 0 | 0 | **0** |
| 7 | 4 | (A, hit) → B | −0.1 | 0 | max(stick 0.1, hit 0) = 0.1 | 0.1 | −0.1 + 0.1(0.2) = **−0.08** |
| 8 | 4 | (B, stick) → END | 0.1 | −1 | 0 | −1 | 0.1 + 0.1(−1.1) = **−0.01** |

**Pass 2**

| # | Game | (s, a) → s' | old Q | r | max Q(s',·) | target | new Q |
|---|---|---|---|---|---|---|---|
| 9 | 1 | (A, hit) → B | −0.08 | 0 | max(stick −0.01, hit 0) = **0** | 0 | −0.08 + 0.1(0.08) = **−0.072** |
| 10 | 1 | (B, stick) → END | −0.01 | +1 | 0 | 1 | −0.01 + 0.1(1.01) = **0.091** |
| 11 | 2 | (A, hit) → END | −0.072 | −1 | 0 | −1 | −0.072 + 0.1(−0.928) = **−0.1648** |
| 12 | 3 | (C, hit) → D | 0 | 0 | 0 | 0 | **0** |
| 13 | 3 | (D, hit) → E | 0 | 0 | 0 | 0 | **0** |
| 14 | 3 | (E, stick) → END | 0 | 0 | 0 | 0 | **0** |
| 15 | 4 | (A, hit) → B | −0.1648 | 0 | max(0.091, 0) = 0.091 | 0.091 | −0.1648 + 0.1(0.2558) = **−0.13922** |
| 16 | 4 | (B, stick) → END | 0.091 | −1 | 0 | −1 | 0.091 + 0.1(−1.091) = **−0.0181** |

Final Q-table:

| State | Q(stick) | Q(hit) | Greedy |
|---|---|---|---|
| A (18, no) | 0 (untried) | −0.13922 | stick |
| B (20, no) | −0.0181 | 0 (untried) | hit |
| C (17, yes) | 0 (untried) | 0 | tie |
| D (17, no) | 0 (untried) | 0 | tie |
| E (21, no) | 0 | 0 (untried) | tie |

The difference from TD at update 9: Q-learning takes the max at B, and the untried Q(B, hit) = 0
beats Q(B, stick) = −0.01, so its target is 0, not −0.01.

An untried action's 0 is only the **initial value**, not an estimate from experience: the greedy
"hit at 20" and "stick at 18" above come from untried zeros beating slightly negative tried values,
not from evidence that they are good (hitting at 20 is actually terrible).

### Why the four tables disagree

Model-based (V(A) = −0.3333) and Monte Carlo (−0.3333) both use all the data equally and agree
here; TD and Q-learning move only 10% toward each target and saw each transition just twice, so
they are still close to their zero start (V(A) = −0.140, Q(A,hit) = −0.139), and the result depends
on update order. Q-learning also evaluates the greedy policy (max) instead of the fixed one.
With four games none of them is close to the true values. Replaying fixed histories only checks
the update arithmetic; it does not test action selection or exploration.
