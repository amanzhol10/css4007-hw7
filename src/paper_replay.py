import csv
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from learners import END, EveryVisitMC, ModelBased, QLearning, TD0, fixed_policy_action

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "paper-replay"
ALPHA = Fraction(1, 10)
GAMMA = Fraction(1)
ZERO = Fraction(0)
ACTION_NAME = {0: "stick", 1: "hit"}
LINES = []


def out(text=""):
    LINES.append(text)
    print(text)


def fmt(x):
    x = Fraction(x)
    d = x.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    if d == 1:
        s = format(Decimal(x.numerator) / Decimal(x.denominator), "f")
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return s
    return f"{x} (~{float(x):.6f})"


def ratio(n, d):
    return Fraction(n, d)


def load():
    with open(ROOT / "data" / "states.csv", newline="") as f:
        sums = {r["label"]: int(r["player_sum"]) for r in csv.DictReader(f)}
    games = defaultdict(list)
    with open(ROOT / "data" / "paper-games.csv", newline="") as f:
        for r in csv.DictReader(f):
            games[int(r["game"])].append(
                (r["state"], int(r["action"]), r["next_state"], int(r["reward"]))
            )
    return sums, [games[g] for g in sorted(games)]


def main():
    sums, games = load()
    labels = sorted(sums)
    policy = lambda s: fixed_policy_action(sums[s])
    program = {}
    tables = defaultdict(list)

    out("=== MODEL-BASED LEARNING ===")
    model = ModelBased(ratio)
    for g in games:
        for (s, a, s2, r) in g:
            model.observe(s, a, s2, r)
    for (s, a) in sorted(model.sa_count):
        n = model.sa_count[(s, a)]
        out(f"n({s},{ACTION_NAME[a]}) = {n}")
        program[("model", f"n({s};{ACTION_NAME[a]})", "counts")] = Fraction(n)
        tables["model"].append([s, ACTION_NAME[a], "", "count", n])
    for (s, a, s2) in sorted(model.sas_count):
        p = model.probability(s, a, s2)
        rw = model.mean_reward(s, a, s2)
        c = model.sas_count[(s, a, s2)]
        rs = model.sas_reward_sum[(s, a, s2)]
        out(f"({s},{ACTION_NAME[a]},{s2}): count {c}, P = {c}/{model.sa_count[(s, a)]} = {fmt(p)}, reward sum {rs}, mean reward = {fmt(rw)}")
        program[("model", f"P({s2}|{s};{ACTION_NAME[a]})", "probability")] = p
        program[("model", f"R({s};{ACTION_NAME[a]};{s2})", "mean reward")] = rw
        tables["model"].append([s, ACTION_NAME[a], s2, "P", fmt(p)])
        tables["model"].append([s, ACTION_NAME[a], s2, "R", fmt(rw)])
    for (s, a) in [(l, 1 - policy(l)) for l in labels]:
        if (s, a) not in model.sa_count:
            out(f"({s},{ACTION_NAME[a]}): unobserved")

    history, converged, missing, affected = model.evaluate(policy, ZERO, GAMMA, None, 2)
    for k, v in enumerate(history, start=1):
        out(f"Sweep {k}: " + ", ".join(f"V{k}({s}) = {fmt(v[s])}" for s in labels))
        for s in labels:
            program[("model", f"V({s})", f"sweep {k}")] = v[s]
            tables["sweeps"].append([k, s, fmt(v[s])])
    out(f"missing states: {sorted(missing)}; affected by missing successors: {sorted(affected)}")

    out()
    out("=== DIRECT EVALUATION (EVERY-VISIT MONTE CARLO) ===")
    mc = EveryVisitMC(GAMMA, ZERO)
    for gi, g in enumerate(games, start=1):
        recs = mc.process_game(g)
        for step, (s, a, ret) in enumerate(recs, start=1):
            out(f"game {gi} step {step}: state {s}, return = {fmt(ret)}")
            program[("MC", f"G(g{gi}.s{step};{s})", "return")] = ret
            tables["mc_returns"].append([gi, step, s, fmt(ret)])
    avg = mc.averages(ratio)
    for s in labels:
        out(f"V({s}) = sum {fmt(mc.sums[s])} / N {mc.counts[s]} = {fmt(avg[s])}")
        program[("MC", f"V({s})", "average")] = avg[s]
        program[("MC", f"N({s})", "count")] = Fraction(mc.counts[s])
        tables["mc"].append([s, mc.counts[s], fmt(mc.sums[s]), fmt(avg[s])])

    out()
    out("=== TD(0), alpha = 1/10, gamma = 1 ===")
    td = TD0(ALPHA, GAMMA, ZERO)
    k = 0
    for p in (1, 2):
        out(f"--- pass {p} ---")
        for gi, g in enumerate(games, start=1):
            for (s, a, s2, r) in g:
                k += 1
                u = td.update(s, a, s2, r)
                out(f"update {k} (pass {p}, game {gi}): V({s}) old {fmt(u['old'])}, r {r}, V({s2}) {fmt(u['successor'])}, target {fmt(u['target'])}, new {fmt(u['new'])}")
                program[("TD0", f"V({s})", f"update {k}")] = u["new"]
                tables["td"].append([k, p, gi, s, ACTION_NAME[a], s2, fmt(u["old"]), r, fmt(u["successor"]), fmt(u["target"]), fmt(u["new"])])
    for s in labels:
        out(f"final V({s}) = {fmt(td.values[s])}")
        program[("TD0", f"V({s})", "final")] = td.values[s]

    out()
    out("=== Q-LEARNING, alpha = 1/10, gamma = 1 ===")
    ql = QLearning(ALPHA, GAMMA, ZERO)
    k = 0
    for p in (1, 2):
        out(f"--- pass {p} ---")
        for gi, g in enumerate(games, start=1):
            for (s, a, s2, r) in g:
                k += 1
                u = ql.update(s, a, s2, r)
                out(f"update {k} (pass {p}, game {gi}): Q({s},{ACTION_NAME[a]}) old {fmt(u['old'])}, r {r}, max Q({s2}) {fmt(u['successor'])}, target {fmt(u['target'])}, new {fmt(u['new'])}")
                program[("Q", f"Q({s};{ACTION_NAME[a]})", f"update {k}")] = u["new"]
                tables["q"].append([k, p, gi, s, ACTION_NAME[a], s2, fmt(u["old"]), r, fmt(u["successor"]), fmt(u["target"]), fmt(u["new"])])
    for s in labels:
        qs, qh = ql.q[s][0], ql.q[s][1]
        if qs > qh:
            greedy = "stick"
        elif qh > qs:
            greedy = "hit"
        else:
            greedy = "tie (stick = hit)"
        out(f"final Q({s}): stick {fmt(qs)}, hit {fmt(qh)}, greedy: {greedy}")
        program[("Q", f"Q({s};stick)", "final")] = qs
        program[("Q", f"Q({s};hit)", "final")] = qh
        tables["q_final"].append([s, fmt(qs), fmt(qh), greedy])

    out()
    out("=== PAPER VERSUS PROGRAM ===")
    rows = []
    with open(ROOT / "paper" / "paper-results.csv", newline="") as f:
        for r in csv.DictReader(f):
            key = (r["method"], r["item"], r["step"])
            paper = Fraction(r["value"])
            prog = program.get(key)
            diff = None if prog is None else prog - paper
            rows.append([r["method"], r["item"], r["step"], fmt(paper), "missing" if prog is None else fmt(prog), "n/a" if diff is None else fmt(diff)])
    out("| method | state / state-action | sweep / pass / update | paper | program | difference |")
    out("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        out("| " + " | ".join(c.replace("|", "\\|") for c in r) + " |")
    bad = [r for r in rows if r[5] != "0"]
    out(f"rows compared: {len(rows)}; rows with a nonzero difference or missing: {len(bad)}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replay.txt").write_text("\n".join(LINES) + "\n")
    heads = {
        "model": ["state", "action", "next", "kind", "value"],
        "sweeps": ["sweep", "state", "value"],
        "mc_returns": ["game", "step", "state", "return"],
        "mc": ["state", "count", "sum_of_returns", "average"],
        "td": ["update", "pass", "game", "state", "action", "next", "old", "reward", "successor", "target", "new"],
        "q": ["update", "pass", "game", "state", "action", "next", "old", "reward", "max_successor", "target", "new"],
        "q_final": ["state", "q_stick", "q_hit", "greedy"],
    }
    for name, data in tables.items():
        with open(OUT / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(heads[name])
            w.writerows(data)
    with open(OUT / "paper_vs_program.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "item", "step", "paper", "program", "difference"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
