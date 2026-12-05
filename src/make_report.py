import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FP = ROOT / "outputs" / "fixed-policy"
QL = ROOT / "outputs" / "q-learning"
SEEDS = (11, 22, 33)
CHECKPOINTS = (100, 1000, 10000)
METHODS = ("model", "mc", "td0")


def read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def plots():
    blocks = read(QL / "training_blocks.csv")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, eps in zip(axes, ("0.2", "0.0")):
        for seed in SEEDS:
            pts = [(int(r["block"]), float(r["mean_training_reward"])) for r in blocks if r["seed"] == str(seed) and r["epsilon"] == eps]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], label=f"seed {seed}", alpha=0.85)
        ax.set_title(f"TRAINING mean reward per 1,000 games, epsilon = {eps}")
        ax.set_xlabel("block of 1,000 training games")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("mean reward (behaviour policy while learning)")
    fig.tight_layout()
    fig.savefig(QL / "training_curves.png", dpi=130)
    plt.close(fig)

    ev = read(QL / "evaluation.csv")
    names = ["baseline hit-below-20", "Q-learning epsilon 0.2", "Q-learning epsilon 0.0"]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.25
    for i, name in enumerate(names):
        vals = [float(r["mean_reward"]) for seed in SEEDS for r in ev if r["training_seed"] == str(seed) and r["policy"] == name]
        ax.bar([j + (i - 1) * width for j in range(3)], vals, width, label=name)
    ax.set_xticks(range(3))
    ax.set_xticklabels([f"train seed {s}\neval seed {1000 + s}" for s in SEEDS])
    ax.set_ylabel("mean reward over 10,000 EVALUATION games")
    ax.set_title("Frozen-policy evaluation (greedy, no updates)")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(QL / "evaluation_bars.png", dpi=130)
    plt.close(fig)


def fixed_policy_tables():
    rows = read(FP / "estimates.csv")
    data = {}
    for r in rows:
        key = (int(r["seed"]), int(r["games"]), r["method"], int(r["player_sum"]), int(r["dealer_showing"]), int(r["usable_ace"]))
        data[key] = r
    lines = []
    for seed in SEEDS:
        for games in CHECKPOINTS:
            for method in METHODS:
                for ace in (0, 1):
                    lines.append(f"### seed {seed}, {games} games, {method}, usable ace = {ace}")
                    lines.append("")
                    lines.append("Each cell: value (visit count); `--` means no estimate (state never observed).")
                    lines.append("")
                    lines.append("| sum \\ dealer | " + " | ".join(str(d) for d in range(1, 11)) + " |")
                    lines.append("| --- | " + " | ".join("---" for _ in range(10)) + " |")
                    lo = 12 if ace else 4
                    for total in range(lo, 22):
                        cells = []
                        for d in range(1, 11):
                            r = data.get((seed, games, method, total, d, ace))
                            if r is None or r["value"] == "":
                                cells.append("--")
                            else:
                                cells.append(f"{float(r['value']):.2f} ({r['visits']})")
                        lines.append(f"| {total} | " + " | ".join(cells) + " |")
                    lines.append("")
    (FP / "value_tables.md").write_text("\n".join(lines) + "\n")

    final = {k: v for k, v in data.items() if k[0] == 11 and k[1] == 10000 and k[2] == "mc"}
    ranked = sorted(final.items(), key=lambda kv: int(kv[1]["visits"]), reverse=True)
    frequent = [k for k, v in ranked[:4]]
    rare = [k for k, v in ranked if 3 <= int(v["visits"]) <= 12][:4]
    out = ["| state (sum, dealer, ace) | class | games | visits | model | MC | TD(0) |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for label, group in (("frequent", frequent), ("rare", rare)):
        for k in group:
            for games in CHECKPOINTS:
                cells = []
                visits = ""
                for m in METHODS:
                    r = data.get((11, games, m, k[3], k[4], k[5]))
                    if r is None or r["value"] == "":
                        cells.append("--")
                    else:
                        cells.append(f"{float(r['value']):.3f}")
                    if r is not None and m == "mc":
                        visits = r["visits"]
                out.append(f"| ({k[3]}, {k[4]}, {k[5]}) | {label} | {games} | {visits} | " + " | ".join(cells) + " |")
    (FP / "state_comparison_seed11.md").write_text("\n".join(out) + "\n")

    spread = defaultdict(list)
    for (seed, games, method, ps, d, ace), r in data.items():
        if games == 10000 and r["value"] != "" and int(r["visits"]) >= 200:
            spread[(seed, method)].append(float(r["value"]))
    summary = ["| seed | method | states with >= 200 visits | mean value over those states |", "| --- | --- | --- | --- |"]
    for k in sorted(spread):
        v = spread[k]
        summary.append(f"| {k[0]} | {k[1]} | {len(v)} | {sum(v) / len(v):.4f} |")
    (FP / "frequent_state_summary.md").write_text("\n".join(summary) + "\n")

    maxdiff = []
    for seed in SEEDS:
        for (s_, g_, m_, ps, d, ace), r in data.items():
            pass
    pairs = defaultdict(dict)
    for (seed, games, method, ps, d, ace), r in data.items():
        if games == 10000 and r["value"] != "" and int(r["visits"]) >= 200:
            pairs[(seed, ps, d, ace)][method] = float(r["value"])
    diffs = []
    for seed in SEEDS:
        a = [abs(v["model"] - v["mc"]) for k, v in pairs.items() if k[0] == seed and "model" in v and "mc" in v]
        b = [abs(v["td0"] - v["mc"]) for k, v in pairs.items() if k[0] == seed and "td0" in v and "mc" in v]
        diffs.append(f"seed {seed}: mean |model - MC| = {sum(a) / len(a):.4f}, mean |TD - MC| = {sum(b) / len(b):.4f} over {len(a)} states with >= 200 visits")
    (FP / "method_gaps.txt").write_text("\n".join(diffs) + "\n")
    print("\n".join(diffs))


if __name__ == "__main__":
    plots()
    fixed_policy_tables()
