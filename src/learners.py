from collections import defaultdict

END = "END"


def fixed_policy_action(player_sum):
    return 1 if player_sum < 20 else 0


class ModelBased:
    def __init__(self, ratio):
        self.ratio = ratio
        self.sa_count = defaultdict(int)
        self.sas_count = defaultdict(int)
        self.sas_reward_sum = defaultdict(int)

    def observe(self, s, a, s2, r):
        self.sa_count[(s, a)] += 1
        self.sas_count[(s, a, s2)] += 1
        self.sas_reward_sum[(s, a, s2)] += r

    def probability(self, s, a, s2):
        return self.ratio(self.sas_count[(s, a, s2)], self.sa_count[(s, a)])

    def mean_reward(self, s, a, s2):
        return self.ratio(self.sas_reward_sum[(s, a, s2)], self.sas_count[(s, a, s2)])

    def evaluate(self, policy, zero, gamma, tolerance=None, max_sweeps=10000):
        states = set()
        successors = defaultdict(list)
        for (s, a, s2) in self.sas_count:
            states.add(s)
            if s2 != END:
                states.add(s2)
            successors[(s, a)].append(s2)
        order = sorted(states)
        missing = {s for s in states if (s, policy(s)) not in self.sa_count}
        affected = set()
        for s in states - missing:
            for s2 in successors[(s, policy(s))]:
                if s2 != END and s2 in missing:
                    affected.add(s)
        values = {s: zero for s in states}
        history = []
        converged = False
        for _ in range(max_sweeps):
            new = {}
            for s in order:
                if s in missing:
                    new[s] = zero
                    continue
                a = policy(s)
                total = zero
                for s2 in successors[(s, a)]:
                    nxt = zero if (s2 == END or s2 in missing) else values[s2]
                    total += self.probability(s, a, s2) * (self.mean_reward(s, a, s2) + gamma * nxt)
                new[s] = total
            delta = max((abs(new[s] - values[s]) for s in order), default=zero)
            values = new
            history.append(dict(values))
            if tolerance is not None and delta < tolerance:
                converged = True
                break
        return history, converged, missing, affected


class EveryVisitMC:
    def __init__(self, gamma, zero):
        self.gamma = gamma
        self.zero = zero
        self.sums = defaultdict(lambda: zero)
        self.counts = defaultdict(int)

    def process_game(self, transitions):
        g = self.zero
        records = []
        for (s, a, s2, r) in reversed(transitions):
            g = r + self.gamma * g
            records.append((s, a, g))
        records.reverse()
        for (s, a, g) in records:
            self.sums[s] += g
            self.counts[s] += 1
        return records

    def averages(self, ratio):
        return {s: ratio(self.sums[s], self.counts[s]) for s in self.counts}


class TD0:
    def __init__(self, alpha, gamma, zero):
        self.alpha = alpha
        self.gamma = gamma
        self.zero = zero
        self.values = defaultdict(lambda: zero)
        self.visits = defaultdict(int)

    def update(self, s, a, s2, r):
        old = self.values[s]
        successor = self.zero if s2 == END else self.values[s2]
        target = r + self.gamma * successor
        new = old + self.alpha * (target - old)
        self.values[s] = new
        self.visits[s] += 1
        return {"state": s, "action": a, "next": s2, "old": old, "reward": r,
                "successor": successor, "target": target, "new": new}


class QLearning:
    def __init__(self, alpha, gamma, zero):
        self.alpha = alpha
        self.gamma = gamma
        self.zero = zero
        self.q = defaultdict(lambda: [zero, zero])
        self.visits = defaultdict(lambda: [0, 0])

    def update(self, s, a, s2, r):
        old = self.q[s][a]
        successor = self.zero if s2 == END else max(self.q[s2][0], self.q[s2][1])
        target = r + self.gamma * successor
        new = old + self.alpha * (target - old)
        self.q[s][a] = new
        self.visits[s][a] += 1
        return {"state": s, "action": a, "next": s2, "old": old, "reward": r,
                "successor": successor, "target": target, "new": new}
