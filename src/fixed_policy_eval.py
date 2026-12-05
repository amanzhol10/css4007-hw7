import csv
from pathlib import Path

import gymnasium as gym

from learners import END, EveryVisitMC, ModelBased, TD0, fixed_policy_action

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "fixed-policy"
SEEDS = (11, 22, 33)
GAMES = 10000
CHECKPOINTS = (100, 1000, 10000)
ALPHA = 0.1
GAMMA = 1.0
TOLERANCE = 0.000001
MAX_SWEEPS = 10000
ACTION_LIMIT = 100


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def collect(seed):
    env = make_env()
    rows = []
    cutoffs = 0
    obs, _ = env.reset(seed=seed)
    for game in range(1, GAMES + 1):
        if game > 1:
            obs, _ = env.reset()
        step = 0
        game_rows = []
        finished = False
        while step < ACTION_LIMIT:
            step += 1
            action = fixed_policy_action(obs[0])
            nxt, reward, terminated, truncated, _ = env.step(action)
            game_rows.append([seed, game, step, obs[0], obs[1], int(obs[2]), action, int(reward), nxt[0], nxt[1], int(nxt[2]), int(terminated)])
            obs = nxt
            if terminated or truncated:
                finished = True
                break
        if finished:
            rows.extend(game_rows)
        else:
            cutoffs += 1
    env.close()
    return rows, cutoffs


def save_games(seed, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"games_seed{seed}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "game", "step", "player_sum", "dealer_showing", "usable_ace", "action", "reward", "next_player_sum", "next_dealer_showing", "next_usable_ace", "terminal"])
        w.writerows(rows)


def load_games(seed):
    games = []
    current = None
    last = None
    with open(OUT / f"games_seed{seed}.csv", newline="") as f:
        for r in csv.DictReader(f):
            g = int(r["game"])
            if g != last:
                current = []
                games.append(current)
                last = g
            s = (int(r["player_sum"]), int(r["dealer_showing"]), int(r["usable_ace"]))
            if int(r["terminal"]):
                s2 = END
            else:
                s2 = (int(r["next_player_sum"]), int(r["next_dealer_showing"]), int(r["next_usable_ace"]))
            current.append((s, int(r["action"]), s2, int(r["reward"])))
    return games


def ratio(n, d):
    return n / d


def run_seed(seed, games, writer, status_rows):
    mc = EveryVisitMC(GAMMA, 0.0)
    td = TD0(ALPHA, GAMMA, 0.0)
    policy = lambda s: fixed_policy_action(s[0])
    for idx, g in enumerate(games, start=1):
        mc.process_game(g)
        for (s, a, s2, r) in g:
            td.update(s, a, s2, r)
        if idx in CHECKPOINTS:
            model = ModelBased(ratio)
            for gg in games[:idx]:
                for (s, a, s2, r) in gg:
                    model.observe(s, a, s2, r)
            history, converged, missing, affected = model.evaluate(policy, 0.0, GAMMA, TOLERANCE, MAX_SWEEPS)
            mv = history[-1]
            status_rows.append([seed, idx, len(history), converged, len(missing), len(affected)])
            avg = mc.averages(ratio)
            states = sorted({s for (s, a) in model.sa_count} | {s2 for (s, a, s2) in model.sas_count if s2 != END})
            for s in states:
                visits = mc.counts[s]
                if s in missing:
                    mstatus, mval = "unobserved", ""
                elif s in affected:
                    mstatus, mval = "affected_by_missing_successor", repr(mv[s])
                else:
                    mstatus, mval = "estimated", repr(mv[s])
                writer.writerow([seed, idx, "model", s[0], s[1], s[2], visits, mval, mstatus])
                if visits:
                    writer.writerow([seed, idx, "mc", s[0], s[1], s[2], visits, repr(avg[s]), "estimated"])
                    writer.writerow([seed, idx, "td0", s[0], s[1], s[2], td.visits[s], repr(td.values[s]), "estimated"])
                else:
                    writer.writerow([seed, idx, "mc", s[0], s[1], s[2], 0, "", "unobserved_as_source"])
                    writer.writerow([seed, idx, "td0", s[0], s[1], s[2], 0, "", "unobserved_as_source"])


def main():
    status_rows = []
    cut_rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "estimates.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "games", "method", "player_sum", "dealer_showing", "usable_ace", "visits", "value", "status"])
        for seed in SEEDS:
            rows, cutoffs = collect(seed)
            save_games(seed, rows)
            cut_rows.append([seed, cutoffs])
            games = load_games(seed)
            run_seed(seed, games, w, status_rows)
    with open(OUT / "model_convergence.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "games", "sweeps", "converged", "unobserved_states", "states_affected_by_missing_successors"])
        w.writerows(status_rows)
    with open(OUT / "cutoffs.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "cutoff_games_excluded"])
        w.writerows(cut_rows)
    for r in status_rows:
        print(r)
    print(cut_rows)


if __name__ == "__main__":
    main()
