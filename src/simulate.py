"""Part D — learn from simulated Blackjack games (Gymnasium Blackjack-v1, natural=False, sab=False).

Run:  python src/simulate.py
Writes outputs/fixed-policy/, outputs/q-learning/, outputs/plots/, outputs/summary.md

Learners only see observations (player sum, dealer showing, usable ace), actions, rewards and
whether the game ended. Hidden cards / env internals are never read.
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np

from learners import ANAME, END, ModelBased, MonteCarlo, QLearning, TD0

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
SEEDS = (11, 22, 33)
EVAL_SEED = {11: 1011, 22: 1022, 33: 1033}
N_FIXED, CHECKPOINTS = 10_000, (100, 1_000, 10_000)
N_TRAIN, N_EVAL, BLOCK = 50_000, 10_000, 1_000
ALPHA, GAMMA, EPSILONS = 0.1, 1.0, (0.2, 0.0)
SAFETY = 100  # max player actions per game
SUMS, DEALER = range(4, 22), range(1, 11)


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def obs_key(o):
    return (int(o[0]), int(o[1]), int(o[2]))


def fixed_policy(s):
    return 1 if s[0] < 20 else 0  # hit below 20


def play(env, seed_first, choose, first_reset_seed, on_step=None):
    """Play one game. choose(state) -> action. Returns (transitions, reward, outcome, cutoff, rows)."""
    o, _ = env.reset(seed=first_reset_seed) if first_reset_seed is not None else env.reset()
    s = obs_key(o)
    transitions, total, steps = [], 0.0, 0
    while True:
        a = choose(s)
        o2, r, term, trunc, _ = env.step(a)
        steps += 1
        total += r
        s2 = END if term else obs_key(o2)  # terminal transitions become END for the learners
        transitions.append((s, a, float(r), s2, bool(term), obs_key(o2)))
        if on_step is not None:  # online learning: update right after each transition
            on_step(s, a, float(r), s2)
        if term:
            outcome = "win" if r > 0 else "loss" if r < 0 else "draw"
            return transitions, total, outcome, False
        if trunc or steps >= SAFETY:
            return transitions, total, "cutoff", True
        s = s2


# ----------------------------------------------------------------------------- tables
def value_table(values, counts, ace, fmt="{:+.3f}"):
    head = "| sum \\ dealer | " + " | ".join("A" if d == 1 else str(d) for d in DEALER) + " |"
    lines = [head, "|" + " --- |" * (len(DEALER) + 1)]
    for p in SUMS:
        if ace and p < 12:
            continue  # a usable ace means the sum is at least 12
        cells = []
        for d in DEALER:
            s = (p, d, ace)
            n = counts.get(s, 0)
            v = values.get(s)
            cells.append("—" if n == 0 else ("missing" if v is None else f"{fmt.format(v)} ({n})"))
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_values_csv(path, methods, counts):
    keys = sorted({s for m in methods.values() for s in m} | set(counts))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_sum", "dealer_showing", "usable_ace", "visits"] + list(methods))
        for s in keys:
            w.writerow(list(s) + [counts.get(s, 0)] +
                       ["" if methods[m].get(s) is None else f"{methods[m][s]:.6f}" for m in methods])


# ----------------------------------------------------------------------------- part D1
def fixed_policy_part(summary):
    base = OUT / "fixed-policy"
    base.mkdir(parents=True, exist_ok=True)
    compare_rows = []
    summary.append("## Fixed-policy evaluation (hit below 20)\n")
    for seed in SEEDS:
        env = make_env()
        log = []
        games = []
        for g in range(N_FIXED):
            tr, total, outcome, cut = play(env, None, fixed_policy, seed if g == 0 else None)
            games.append((tr, outcome, cut))
            for i, (s, a, r, s2, term, raw2) in enumerate(tr, 1):
                log.append([seed, g, i, *s, a, r, *raw2, int(term), "END" if s2 == END else ""])
        env.close()
        with open(base / f"games_seed{seed}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace", "action",
                        "reward", "next_player_sum", "next_dealer_showing", "next_usable_ace",
                        "terminated", "learner_next_state"])
            w.writerows(log)
        cutoffs = sum(c for _, _, c in games)

        mb, mc, td = ModelBased(), MonteCarlo(), TD0(alpha=ALPHA)
        visits = defaultdict(int)
        md = [f"# Fixed-policy estimates — seed {seed}\n",
              f"Games: {N_FIXED}, cut-offs: {cutoffs}. Cells show value (visits); — = never visited; "
              "`missing` = visited but no estimate.\n"]
        for g, (tr, outcome, cut) in enumerate(games, 1):
            if cut:
                continue  # incomplete game: not a full Monte Carlo return; excluded everywhere
            for s, a, r, s2, *_ in tr:
                mb.observe(s, a, r, s2)
                td.update(s, r, s2)
                visits[s] += 1
            mc.observe_game([(s, a, r, s2) for s, a, r, s2, *_ in tr], g)
            if g in CHECKPOINTS:
                hist, info = mb.evaluate(fixed_policy, tol=1e-6, max_sweeps=10_000)
                vals = {"model_based": hist[-1], "monte_carlo": mc.V(), "td0": dict(td.v)}
                write_values_csv(base / f"values_seed{seed}_{g}.csv", vals, visits)
                md.append(f"## After {g} games\n")
                md.append(f"Model-based evaluation: {info['sweeps']} sweeps, final max change "
                          f"{info['final_delta']:.2e}, {'converged' if info['converged'] else 'NOT converged'}; "
                          f"states with unobserved policy action: {len(info['missing_policy_pair'])}; "
                          f"states affected by missing successors: {len(info['affected'])}; "
                          f"observed (s,a) pairs: {len(mb.n_sa)}.\n")
                for name, v in vals.items():
                    for ace in (0, 1):
                        md.append(f"### {name} — {'usable ace' if ace else 'no usable ace'}\n")
                        md.append(value_table(v, visits, ace) + "\n")
                for s in [(13, 10, 0), (16, 10, 0), (20, 10, 0), (19, 6, 0), (18, 1, 1), (21, 1, 1),
                          (12, 2, 1), (20, 1, 1)]:
                    compare_rows.append([seed, g, s, visits.get(s, 0),
                                         vals["model_based"].get(s), vals["monte_carlo"].get(s),
                                         vals["td0"].get(s) if s in td.v else None])
        (base / f"estimates_seed{seed}.md").write_text("\n".join(md))
        summary.append(f"- seed {seed}: {N_FIXED} games, cut-offs {cutoffs}, distinct states "
                       f"{len(visits)}, model-based converged in {info['sweeps']} sweeps "
                       f"(final change {info['final_delta']:.1e}); "
                       f"[tables](fixed-policy/estimates_seed{seed}.md), [log](fixed-policy/games_seed{seed}.csv)")

    f = lambda x: "—" if x is None else f"{x:+.3f}"
    lines = ["\n### Method comparison at selected states\n",
             "| Seed | Games | State (sum, dealer, ace) | Visits | Model-based | Monte Carlo | TD(0) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for seed, g, s, n, a, b, c in compare_rows:
        lines.append(f"| {seed} | {g} | {s} | {n} | {f(a)} | {f(b)} | {f(c)} |")
    summary.extend(lines)
    (base / "comparison.md").write_text("\n".join(lines[1:]) + "\n")


# ----------------------------------------------------------------------------- part D2
def evaluate(policy_fn, seed):
    env = make_env()
    res = defaultdict(int)
    total = 0.0
    for g in range(N_EVAL):
        _, r, outcome, cut = play(env, None, policy_fn, seed if g == 0 else None)
        res[outcome] += 1
        if not cut:
            total += r
    env.close()
    n = N_EVAL - res["cutoff"]
    return dict(wins=res["win"], losses=res["loss"], draws=res["draw"], cutoffs=res["cutoff"],
                mean=total / n)


def policy_table(ql, ace, rng=None):
    head = "| sum \\ dealer | " + " | ".join("A" if d == 1 else str(d) for d in DEALER) + " |"
    lines = [head, "|" + " --- |" * (len(DEALER) + 1)]
    for p in range(12, 22):
        cells = []
        for d in DEALER:
            s = (p, d, ace)
            if (s, 0) not in ql.n and (s, 1) not in ql.n:
                cells.append("·")
                continue
            tied = ql.greedy(s)
            cells.append("H/S" if len(tied) > 1 else ("H" if tied[0] == 1 else "S"))
        lines.append(f"| {p} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def q_learning_part(summary):
    base = OUT / "q-learning"
    base.mkdir(parents=True, exist_ok=True)
    curves = {}
    results = []
    for eps in EPSILONS:
        for seed in SEEDS:
            ql = QLearning(alpha=ALPHA, gamma=GAMMA)
            ql.keep_log = False
            rng = np.random.default_rng(seed)  # exploration + tie-breaking
            env = make_env()

            def choose(s):
                if eps > 0 and rng.random() < eps:
                    return int(rng.integers(0, 2))
                return ql.greedy(s, rng)

            rewards, cut = [], 0
            for g in range(N_TRAIN):
                tr, total, outcome, c = play(env, None, choose, seed if g == 0 else None,
                                             on_step=ql.update)
                if c:
                    cut += 1
                else:
                    rewards.append(total)
            env.close()
            blocks = [float(np.mean(rewards[i:i + BLOCK])) for i in range(0, len(rewards), BLOCK)]
            curves[(eps, seed)] = blocks
            tag = f"eps{eps}_seed{seed}"
            with open(base / f"q_{tag}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["player_sum", "dealer_showing", "usable_ace", "Q_stick", "Q_hit",
                            "visits_stick", "visits_hit", "greedy"])
                for s in sorted({k[0] for k in ql.n}):
                    tied = ql.greedy(s)
                    w.writerow(list(s) + [f"{ql.q[(s, 0)]:.6f}", f"{ql.q[(s, 1)]:.6f}", ql.n.get((s, 0), 0),
                                          ql.n.get((s, 1), 0), "tie" if len(tied) > 1 else ANAME[tied[0]]])
            pol = [f"# Greedy policy — epsilon {eps}, training seed {seed}\n",
                   "H = hit, S = stick, H/S = exact tie, · = never visited\n"]
            for ace in (1, 0):
                pol.append(f"## {'Usable ace' if ace else 'No usable ace'}\n")
                pol.append(policy_table(ql, ace) + "\n")
            # visit counts table (both actions)
            for ace in (1, 0):
                pol.append(f"## Visits (stick / hit) — {'usable ace' if ace else 'no usable ace'}\n")
                head = "| sum \\ dealer | " + " | ".join("A" if d == 1 else str(d) for d in DEALER) + " |"
                rows = [head, "|" + " --- |" * 11]
                for p in range(12, 22):
                    rows.append(f"| {p} | " + " | ".join(
                        f"{ql.n.get(((p, d, ace), 0), 0)}/{ql.n.get(((p, d, ace), 1), 0)}" for d in DEALER) + " |")
                pol.append("\n".join(rows) + "\n")
            (base / f"policy_{tag}.md").write_text("\n".join(pol))

            # frozen evaluation: greedy, ties broken by a seeded generator, no exploration, no updates
            ev_rng = np.random.default_rng(EVAL_SEED[seed])
            frozen = lambda s: ql.greedy(s, ev_rng)
            r_q = evaluate(frozen, EVAL_SEED[seed])
            results.append([seed, f"Q-learning ε={eps}", EVAL_SEED[seed], r_q, cut])
            if eps == EPSILONS[0]:
                r_b = evaluate(fixed_policy, EVAL_SEED[seed])
                results.append([seed, "baseline hit<20", EVAL_SEED[seed], r_b, 0])

    # summary table
    summary.append("\n## Q-learning and baseline evaluation (10,000 frozen games each)\n")
    summary.append("| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |")
    summary.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    order = {"baseline hit<20": 0, f"Q-learning ε={EPSILONS[0]}": 1, f"Q-learning ε={EPSILONS[1]}": 2}
    for seed, name, es, r, _ in sorted(results, key=lambda x: (x[0], order[x[1]])):
        summary.append(f"| {seed} | {name} | {es} | {r['wins']} | {r['losses']} | {r['draws']} | "
                       f"{r['cutoffs']} | {r['mean']:+.4f} |")
    train_cut = {f"{n} seed {s}": c for s, n, _, _, c in results if n.startswith("Q")}
    summary.append(f"\nTraining cut-offs (100-action limit): {train_cut}")
    json.dump([[s, n, es, r] for s, n, es, r, _ in results], open(base / "evaluation.json", "w"), indent=1)

    # plot
    (OUT / "plots").mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, eps in zip(axes, EPSILONS):
        for seed in SEEDS:
            ys = curves[(eps, seed)]
            ax.plot(range(1, len(ys) + 1), ys, label=f"training, seed {seed}")
        for seed, name, es, r, _ in results:
            if name == f"Q-learning ε={eps}":
                ax.axhline(r["mean"], ls="--", lw=1, color="black", alpha=0.6)
            if name == "baseline hit<20":
                ax.axhline(r["mean"], ls=":", lw=1, color="red", alpha=0.6)
        ax.set_title(f"Q-learning ε = {eps}: training mean reward per 1,000 games")
        ax.set_xlabel("training block (1,000 games)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("mean reward")
    axes[0].plot([], [], ls="--", color="black", label="frozen greedy evaluation (each seed)")
    axes[0].plot([], [], ls=":", color="red", label="baseline hit<20 evaluation (each seed)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plots" / "q_learning_training.png", dpi=130)
    summary.append("\n![training curves](plots/q_learning_training.png)")


def main():
    summary = [f"# Part D summary\n\nGymnasium {gym.__version__}, numpy {np.__version__}\n"]
    fixed_policy_part(summary)
    q_learning_part(summary)
    (OUT / "summary.md").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
