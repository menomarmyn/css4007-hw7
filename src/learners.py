"""The four learning methods, written from scratch.

All learners work on generic hashable states and the terminal marker END.
A transition is (state, action, reward, next_state) with next_state == END when the game ended.
Actions: 0 = stick, 1 = hit (Gymnasium convention).
"""
from collections import defaultdict

END = "END"
ACTIONS = (0, 1)
ANAME = {0: "stick", 1: "hit"}


class ModelBased:
    """Learns T(s,a,s') and R(s,a,s') from counts, then evaluates a fixed policy on the model."""

    def __init__(self):
        self.n_sa = defaultdict(int)          # N(s, a)
        self.n_sas = defaultdict(int)         # N(s, a, s')
        self.r_sum = defaultdict(float)       # sum of rewards for (s, a, s')

    def observe(self, s, a, r, s2):
        self.n_sa[(s, a)] += 1
        self.n_sas[(s, a, s2)] += 1
        self.r_sum[(s, a, s2)] += r

    def model(self):
        """{(s,a): [(s2, T_hat, R_hat, count), ...]} for observed pairs only."""
        out = defaultdict(list)
        for (s, a, s2), n in self.n_sas.items():
            out[(s, a)].append((s2, n / self.n_sa[(s, a)], self.r_sum[(s, a, s2)] / n, n))
        return out

    def states(self):
        return sorted({s for (s, _a) in self.n_sa})

    def evaluate(self, policy, sweeps=None, tol=None, max_sweeps=10_000):
        """Synchronous policy evaluation on the learned model, V0 = 0.

        Returns (history, info). history[k] = V_k as a dict; states whose policy action was never
        observed get None ("missing") and are never treated as 0. A state whose expected value
        depends on a missing successor is also None and listed in info["affected"].
        """
        model = self.model()
        states = self.states()
        known = [s for s in states if (s, policy(s)) in model]
        missing = [s for s in states if (s, policy(s)) not in model]
        V = {s: 0.0 for s in known}
        history = [dict(V, **{s: None for s in missing})]
        affected = set()
        delta, k, converged = 0.0, 0, False
        limit = sweeps if sweeps is not None else max_sweeps
        while k < limit:
            Vn = {}
            for s in known:
                total, bad = 0.0, False
                for s2, p, rbar, _n in model[(s, policy(s))]:
                    if s2 == END:
                        v2 = 0.0
                    elif s2 in V:
                        v2 = V[s2]
                    else:  # successor seen but its policy action never observed
                        bad = True
                        break
                    total += p * (rbar + 1.0 * v2)
                if bad:
                    affected.add(s)
                else:
                    Vn[s] = total
            # states with missing successors drop out (their values are unknown)
            delta = max((abs(Vn[s] - V[s]) for s in Vn), default=0.0)
            V = Vn
            known = list(Vn)
            k += 1
            history.append(dict(V, **{s: None for s in list(missing) + sorted(affected)}))
            if tol is not None and delta < tol:
                converged = True
                break
        info = {"sweeps": k, "final_delta": delta, "converged": converged,
                "missing_policy_pair": missing, "affected": sorted(affected)}
        return history, info


class MonteCarlo:
    """Every-visit Monte Carlo (direct evaluation), gamma = 1."""

    def __init__(self, gamma=1.0):
        self.gamma = gamma
        self.ret_sum = defaultdict(float)
        self.n = defaultdict(int)
        self.returns_log = []  # (game_id, state, return)

    def observe_game(self, transitions, game_id=None):
        G = 0.0
        visits = []
        for s, a, r, s2 in reversed(transitions):
            G = r + self.gamma * G
            visits.append((s, G))
        for s, G in reversed(visits):
            self.ret_sum[s] += G
            self.n[s] += 1
            self.returns_log.append((game_id, s, G))

    def V(self):
        return {s: self.ret_sum[s] / self.n[s] for s in self.n}


class TD0:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.v = defaultdict(float)
        self.n = defaultdict(int)
        self.log = []

    def update(self, s, r, s2):
        old = self.v[s]
        v2 = 0.0 if s2 == END else self.v[s2]
        target = r + self.gamma * v2
        new = old + self.alpha * (target - old)
        self.v[s] = new
        self.n[s] += 1
        self.log.append(dict(state=s, old=old, reward=r, next_state=s2, next_value=v2,
                             target=target, new=new))
        return new


class QLearning:
    def __init__(self, alpha=0.1, gamma=1.0):
        self.alpha, self.gamma = alpha, gamma
        self.q = defaultdict(float)   # (s, a) -> value, unseen = 0
        self.n = defaultdict(int)
        self.log = []
        self.keep_log = True

    def max_q(self, s):
        return 0.0 if s == END else max(self.q[(s, a)] for a in ACTIONS)

    def update(self, s, a, r, s2):
        old = self.q[(s, a)]
        m = self.max_q(s2)
        target = r + self.gamma * m
        new = old + self.alpha * (target - old)
        self.q[(s, a)] = new
        self.n[(s, a)] += 1
        if self.keep_log:
            self.log.append(dict(state=s, action=a, old=old, reward=r, next_state=s2,
                                 max_next=m, target=target, new=new))
        return new

    def greedy(self, s, rng=None):
        """Greedy action(s); ties broken with rng if given, else all tied actions returned."""
        best = max(self.q[(s, a)] for a in ACTIONS)
        tied = [a for a in ACTIONS if self.q[(s, a)] == best]
        if rng is None:
            return tied
        return tied[0] if len(tied) == 1 else int(rng.choice(tied))
