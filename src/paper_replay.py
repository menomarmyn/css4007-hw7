"""Part C — replay the supplied paper histories with the four learners and compare to the paper.

Run:  python src/paper_replay.py
Writes outputs/paper-replay/replay.txt and outputs/paper-replay/comparison.md (+ .csv)
"""
import csv
import io
from contextlib import redirect_stdout
from pathlib import Path

from learners import ANAME, END, ModelBased, MonteCarlo, QLearning, TD0

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "paper-replay"
LABELS = "ABCDE"

# Values from the original paper work (paper/paper_calculations.md), as written by hand.
PAPER = {
    ("model-based", "V1", "A"): -1 / 3, ("model-based", "V2", "A"): -1 / 3,
    **{("model-based", k, s): 0.0 for k in ("V1", "V2") for s in "BCDE"},
    ("monte-carlo", "average", "A"): -1 / 3, ("monte-carlo", "average", "B"): 0.0,
    **{("monte-carlo", "average", s): 0.0 for s in "CDE"},
    ("monte-carlo", "count", "A"): 3, ("monte-carlo", "count", "B"): 2,
    **{("monte-carlo", "count", s): 1 for s in "CDE"},
}
TD_PAPER = [0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
            -0.073, 0.091, -0.1657, 0, 0, 0, -0.14003, -0.0181]
Q_PAPER = [0, 0.1, -0.1, 0, 0, 0, -0.08, -0.01,
           -0.072, 0.091, -0.1648, 0, 0, 0, -0.13922, -0.0181]


def load():
    states = {}
    with open(ROOT / "data" / "states.csv") as f:
        for r in csv.DictReader(f):
            states[r["label"]] = (int(r["player_sum"]), int(r["dealer_showing"]), int(r["usable_ace"]))
    games = {}
    with open(ROOT / "data" / "paper-games.csv") as f:
        for r in csv.DictReader(f):
            games.setdefault(int(r["game"]), []).append(
                (r["state"], int(r["action"]), float(r["reward"]),
                 END if r["next_state"] == "END" else r["next_state"]))
    return states, [games[g] for g in sorted(games)]


def policy(label_to_obs):
    return lambda s: 1 if label_to_obs[s][0] < 20 else 0  # hit below 20


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    states, games = load()
    pi = policy(states)
    rows = []  # comparison rows

    def cmp(method, what, step, paper, prog):
        rows.append(dict(method=method, item=what, step=step, paper=paper, program=prog,
                         difference=prog - paper))

    buf = io.StringIO()
    with redirect_stdout(buf):
        print("States:", {k: v for k, v in states.items()})
        print("Fixed policy: hit below 20 ->", {s: ANAME[pi(s)] for s in LABELS}, "\n")

        # ---------- 1. model-based ----------
        mb = ModelBased()
        for g in games:
            for s, a, r, s2 in g:
                mb.observe(s, a, r, s2)
        print("=== 1. Model-based learning ===")
        print("Counts N(s,a):", {f"({s},{ANAME[a]})": n for (s, a), n in sorted(mb.n_sa.items())})
        for (s, a), outs in sorted(mb.model().items()):
            for s2, p, rbar, n in outs:
                print(f"  T({s},{ANAME[a]},{s2}) = {n}/{mb.n_sa[(s, a)]} = {p:.6f}   R = {rbar:+.6f}")
        unobs = [f"({s},{ANAME[a]})" for s in LABELS for a in (0, 1) if (s, a) not in mb.n_sa]
        print("Unobserved pairs:", ", ".join(unobs))
        hist, info = mb.evaluate(pi, sweeps=2)
        for k in (1, 2):
            print(f"V{k}:", {s: round(hist[k][s], 6) for s in LABELS})
            for s in LABELS:
                cmp("model-based", s, f"V{k}", PAPER[("model-based", f"V{k}", s)], hist[k][s])
        print()

        # ---------- 2. Monte Carlo ----------
        mc = MonteCarlo()
        for i, g in enumerate(games, 1):
            mc.observe_game(g, game_id=i)
        print("=== 2. Direct evaluation (every-visit Monte Carlo) ===")
        for gid, s, G in mc.returns_log:
            print(f"  game {gid}: visit {s} return {G:+.0f}")
        Vmc = mc.V()
        for s in LABELS:
            print(f"  {s}: n={mc.n[s]} sum={mc.ret_sum[s]:+.0f} average={Vmc[s]:+.6f}")
            cmp("monte-carlo", s, "count", PAPER[("monte-carlo", "count", s)], mc.n[s])
            cmp("monte-carlo", s, "average", PAPER[("monte-carlo", "average", s)], Vmc[s])
        print()

        # ---------- 3. TD(0) ----------
        td = TD0(alpha=0.1)
        print("=== 3. TD(0), alpha 0.1, two passes ===")
        u = 0
        for p in (1, 2):
            for gi, g in enumerate(games, 1):
                for s, a, r, s2 in g:
                    td.update(s, r, s2)
                    e = td.log[-1]
                    print(f"  pass {p} update {u + 1:2d} game {gi}: {s}->{s2}  old {e['old']:+.6f}  r {r:+.0f}"
                          f"  V(s') {e['next_value']:+.6f}  target {e['target']:+.6f}  new {e['new']:+.6f}")
                    cmp("TD(0)", s, f"pass {p}, update {u + 1}", TD_PAPER[u], e["new"])
                    u += 1
            print(f"  after pass {p}:", {s: round(td.v[s], 6) for s in LABELS})
        print()

        # ---------- 4. Q-learning ----------
        ql = QLearning(alpha=0.1)
        print("=== 4. Q-learning, alpha 0.1, two passes, max over stick and hit ===")
        u = 0
        for p in (1, 2):
            for gi, g in enumerate(games, 1):
                for s, a, r, s2 in g:
                    ql.update(s, a, r, s2)
                    e = ql.log[-1]
                    print(f"  pass {p} update {u + 1:2d} game {gi}: ({s},{ANAME[a]})->{s2}  old {e['old']:+.6f}"
                          f"  r {r:+.0f}  maxQ(s') {e['max_next']:+.6f}  target {e['target']:+.6f}  new {e['new']:+.6f}")
                    cmp("Q-learning", f"({s},{ANAME[a]})", f"pass {p}, update {u + 1}", Q_PAPER[u], e["new"])
                    u += 1
        print("  Final Q-table:")
        for s in LABELS:
            tied = ql.greedy(s)
            g = "tie" if len(tied) > 1 else ANAME[tied[0]]
            tried = {a: ("" if (s, a) in ql.n else " (untried)") for a in (0, 1)}
            print(f"    {s}: stick {ql.q[(s, 0)]:+.6f}{tried[0]}  hit {ql.q[(s, 1)]:+.6f}{tried[1]}  greedy: {g}")

    text = buf.getvalue()
    (OUT / "replay.txt").write_text(text)
    print(text)

    with open(OUT / "comparison.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = ["| Method | State / action | Sweep / pass / update | Paper result | Program result | Difference |",
          "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['method']} | {r['item']} | {r['step']} | {r['paper']:.6g} | {r['program']:.10g} | "
                  f"{r['difference']:.2g} |")
    worst = max(abs(r["difference"]) for r in rows)
    md.append(f"\nLargest absolute difference: {worst:.3g} over {len(rows)} compared values.")
    (OUT / "comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[-1:]))


if __name__ == "__main__":
    main()
