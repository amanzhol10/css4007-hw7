import csv
from pathlib import Path

import gymnasium as gym
import numpy as np

from learners import END, QLearning, fixed_policy_action

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "q-learning"
SEEDS = (11, 22, 33)
EVAL_SEEDS = {11: 1011, 22: 1022, 33: 1033}
TRAIN_GAMES = 50000
EVAL_GAMES = 10000
EPSILONS = (0.2, 0.0)
ALPHA = 0.1
GAMMA = 1.0
BLOCK = 1000
ACTION_LIMIT = 100


def make_env():
    return gym.make("Blackjack-v1", natural=False, sab=False)


def to_state(obs):
    return (int(obs[0]), int(obs[1]), int(obs[2]))


def choose(q_values, epsilon, rng):
    if epsilon > 0 and rng.random() < epsilon:
        return int(rng.integers(2))
    if q_values[0] == q_values[1]:
        return int(rng.integers(2))
    return 0 if q_values[0] > q_values[1] else 1


def train(seed, epsilon):
    env = make_env()
    rng = np.random.default_rng(seed)
    learner = QLearning(ALPHA, GAMMA, 0.0)
    rewards = []
    cutoffs = 0
    obs, _ = env.reset(seed=seed)
    for game in range(1, TRAIN_GAMES + 1):
        if game > 1:
            obs, _ = env.reset()
        s = to_state(obs)
        finished = False
        for _ in range(ACTION_LIMIT):
            a = choose(learner.q[s], epsilon, rng)
            nxt, reward, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            s2 = END if done else to_state(nxt)
            learner.update(s, a, s2, int(reward))
            if done:
                rewards.append(int(reward))
                finished = True
                break
            s = s2
        if not finished:
            cutoffs += 1
    env.close()
    return learner, rewards, cutoffs


def evaluate(policy_kind, learner, eval_seed):
    env = make_env()
    rng = np.random.default_rng(eval_seed)
    wins = losses = draws = cutoffs = 0
    total = 0
    obs, _ = env.reset(seed=eval_seed)
    for game in range(1, EVAL_GAMES + 1):
        if game > 1:
            obs, _ = env.reset()
        finished = False
        for _ in range(ACTION_LIMIT):
            s = to_state(obs)
            if policy_kind == "baseline":
                a = fixed_policy_action(s[0])
            else:
                q = learner.q[s] if s in learner.q else [0.0, 0.0]
                a = choose(q, 0.0, rng)
            obs, reward, terminated, truncated, _ = env.step(a)
            if terminated or truncated:
                finished = True
                if reward > 0:
                    wins += 1
                elif reward < 0:
                    losses += 1
                else:
                    draws += 1
                total += int(reward)
                break
        if not finished:
            cutoffs += 1
    env.close()
    completed = wins + losses + draws
    return wins, losses, draws, cutoffs, total / completed


def policy_symbol(q, visits):
    if q[0] > q[1]:
        return "S"
    if q[1] > q[0]:
        return "H"
    return "=" if sum(visits) else "?"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    eval_rows = []
    block_rows = []
    qrows = []
    policy_lines = []
    for seed in SEEDS:
        for eps in EPSILONS:
            learner, rewards, cutoffs = train(seed, eps)
            for b in range(0, len(rewards), BLOCK):
                chunk = rewards[b:b + BLOCK]
                block_rows.append([seed, eps, b // BLOCK + 1, len(chunk), sum(chunk) / len(chunk)])
            for s in sorted(learner.q):
                q = learner.q[s]
                v = learner.visits[s]
                qrows.append([seed, eps, s[2], s[0], s[1], repr(q[0]), repr(q[1]), v[0], v[1], policy_symbol(q, v)])
            for ace in (0, 1):
                policy_lines.append(f"seed {seed}, epsilon {eps}, usable ace = {ace}  (S = stick, H = hit, = tie among visited, ? never visited; rows player sum, columns dealer showing 1..10)")
                policy_lines.append("sum | " + " ".join(f"{d:2d}" for d in range(1, 11)))
                lo = 12 if ace else 4
                for total in range(lo, 22):
                    cells = []
                    for d in range(1, 11):
                        s = (total, d, ace)
                        if s in learner.q:
                            cells.append(f" {policy_symbol(learner.q[s], learner.visits[s])}")
                        else:
                            cells.append(" ?")
                    policy_lines.append(f"{total:3d} | " + " ".join(cells))
                policy_lines.append("")
            eval_seed = EVAL_SEEDS[seed]
            w, l, d, c, m = evaluate("q", learner, eval_seed)
            eval_rows.append([seed, f"Q-learning epsilon {eps}", eval_seed, w, l, d, c, m])
            print(seed, eps, "train cutoffs", cutoffs, "eval", w, l, d, c, m)
        w, l, d, c, m = evaluate("baseline", None, EVAL_SEEDS[seed])
        eval_rows.append([seed, "baseline hit-below-20", EVAL_SEEDS[seed], w, l, d, c, m])
        print(seed, "baseline", w, l, d, c, m)
    with open(OUT / "evaluation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["training_seed", "policy", "evaluation_seed", "wins", "losses", "draws", "cutoffs", "mean_reward"])
        w.writerows(eval_rows)
    with open(OUT / "training_blocks.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "epsilon", "block", "games", "mean_training_reward"])
        w.writerows(block_rows)
    with open(OUT / "q_tables.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "epsilon", "usable_ace", "player_sum", "dealer_showing", "q_stick", "q_hit", "visits_stick", "visits_hit", "greedy"])
        w.writerows(qrows)
    (OUT / "policy_tables.txt").write_text("\n".join(policy_lines) + "\n")


if __name__ == "__main__":
    main()
