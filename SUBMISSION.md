# HW7 submission — Blackjack

## AI-use declaration

I used Claude (Anthropic's AI assistant) for this homework: it wrote the Python code in `src/` (learners, replay, fixed-policy evaluation, Q-learning, report generation), derived and typed the paper calculations in `docs/`, ran the experiments and drafted this file. Handwritten copies/photos of the paper calculations, the fork, the commits and the hand-in are mine. I reviewed the code and results, and I can explain them. (Student: edit this paragraph so it states exactly what you did and matches the course AI-use policy.)

## Setup and reproduction

Python 3.12, gymnasium 1.4.0 (Blackjack-v1, natural=False, sab=False), numpy 2.5.4, matplotlib 3.11.2 (`requirements.txt`).

Windows (PowerShell), in the repository folder:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python src\paper_replay.py
python src\fixed_policy_eval.py
python src\q_learning.py
python src\make_report.py
python src\counting.py
```

- Part C (one command): `python src\paper_replay.py`, output in `outputs/paper-replay/`.
- Part D fixed policy: `python src\fixed_policy_eval.py` (about 3 s), output in `outputs/fixed-policy/`.
- Part D Q-learning and frozen evaluation: `python src\q_learning.py` (about 20 s), output in `outputs/q-learning/`.
- Tables and plots: `python src\make_report.py`. Part A checks: `python src\counting.py`.

Choices I made where the assignment does not decide: one seeded numpy generator (`default_rng(seed)`) drives exploration, exploratory action choice and random tie-breaking in training. In evaluation, ties in the frozen table (never happened among visited states, only for unseen ones) are broken by `default_rng(evaluation seed)`. The environment is seeded only at the first reset of each run. Learners see only the (sum, dealer, ace) observation, reward and terminal flag; terminal transitions are converted to END.

## Part A — Count states and actions

Paper answers and comparison table: [docs/part-a-counting.md](docs/part-a-counting.md). Script check: `outputs/part-a-checks.txt`.

## Part B — Paper calculations

Typed full working: [docs/part-b-paper-calculations.md](docs/part-b-paper-calculations.md). Scans/photos of the handwritten originals: `paper/scans/` (committed before any code in `src/`). No corrections were needed so far; if you add a correction, keep the original page next to it.

## Part C — Reproduce the calculations

Full output: `outputs/paper-replay/replay.txt` (also CSV per method and `paper_vs_program.csv`, all 92 compared rows). The program uses exact fractions, so there is no rounding. Rows compared: 92; rows with a nonzero difference: 0. Selected rows:

| Method | State / state-action | Sweep / pass / update | Paper result | Program result | Difference | Explanation |
| --- | --- | --- | --- | --- | --- | --- |
| model | P(B\|A;hit) | probability | 2/3 (~0.666667) | 2/3 (~0.666667) | 0 | identical, exact arithmetic with fractions |
| model | V(A) | sweep 2 | -1/3 (~-0.333333) | -1/3 (~-0.333333) | 0 | identical, exact arithmetic with fractions |
| model | V(B) | sweep 2 | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| model | V(C) | sweep 2 | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| model | V(D) | sweep 2 | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| model | V(E) | sweep 2 | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| MC | V(A) | average | -1/3 (~-0.333333) | -1/3 (~-0.333333) | 0 | identical, exact arithmetic with fractions |
| MC | V(B) | average | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| MC | V(C) | average | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| MC | V(D) | average | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| MC | V(E) | average | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(A) | update 9 | -0.073 | -0.073 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(A) | update 11 | -0.1657 | -0.1657 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(A) | update 15 | -0.14003 | -0.14003 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(B) | update 16 | -0.0181 | -0.0181 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(A) | final | -0.14003 | -0.14003 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(B) | final | -0.0181 | -0.0181 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(C) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(D) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| TD0 | V(E) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| Q | Q(A;hit) | update 9 | -0.072 | -0.072 | 0 | identical, exact arithmetic with fractions |
| Q | Q(A;hit) | update 11 | -0.1648 | -0.1648 | 0 | identical, exact arithmetic with fractions |
| Q | Q(A;hit) | update 15 | -0.13922 | -0.13922 | 0 | identical, exact arithmetic with fractions |
| Q | Q(B;stick) | update 16 | -0.0181 | -0.0181 | 0 | identical, exact arithmetic with fractions |
| Q | Q(A;hit) | final | -0.13922 | -0.13922 | 0 | identical, exact arithmetic with fractions |
| Q | Q(A;stick) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| Q | Q(B;hit) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| Q | Q(B;stick) | final | -0.0181 | -0.0181 | 0 | identical, exact arithmetic with fractions |
| Q | Q(C;hit) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| Q | Q(C;stick) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| Q | Q(D;hit) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| Q | Q(D;stick) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| Q | Q(E;hit) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |
| Q | Q(E;stick) | final | 0 | 0 | 0 | identical, exact arithmetic with fractions |

Discrepancies: none. The paper values were worked out by hand before the code existed (`paper/paper-results.csv`), and the program matched all of them exactly. The values that look "different between methods" (for example A = -1/3 for the model and Monte Carlo against about -0.14 for TD and Q-learning) are not discrepancies between paper and program; they are real differences between the methods, explained in `docs/part-b-paper-calculations.md` (section 5).

## Part D — Simulated games

### Fixed-policy value estimates

Shared logs: `outputs/fixed-policy/games_seed11.csv`, `games_seed22.csv`, `games_seed33.csv` (10,000 games each; raw Gymnasium next observation and terminal flag; END conversion happens when learners read the file). Checkpoint estimates (100, 1,000, 10,000 games) for model-based, MC and TD(0) with visit counts and status: `outputs/fixed-policy/estimates.csv`. Full value tables by player sum and dealer card, with and without usable ace, with visit counts and `--` for missing: `outputs/fixed-policy/value_tables.md`.

Model-based evaluation (tolerance 0.000001, at most 10,000 sweeps) converged every time:

| Seed | Games | Sweeps used | Converged (tol 1e-6) | Unobserved states | Values affected by missing successors |
| --- | --- | --- | --- | --- | --- |
| 11 | 100 | 6 | True | 0 | 0 |
| 11 | 1000 | 12 | True | 0 | 0 |
| 11 | 10000 | 11 | True | 0 | 0 |
| 22 | 100 | 6 | True | 0 | 0 |
| 22 | 1000 | 10 | True | 0 | 0 |
| 22 | 10000 | 11 | True | 0 | 0 |
| 33 | 100 | 5 | True | 0 | 0 |
| 33 | 1000 | 11 | True | 0 | 0 |
| 33 | 10000 | 11 | True | 0 | 0 |

Unobserved pairs and states: a state that was never seen has no estimate (`--` or an empty value with status `unobserved`); I do not show its initial zero as an estimate, and the model does not fill gaps from the rules of the game. In these runs, every state seen as a successor was also seen as a source (the policy keeps playing until the game ends), so no value was affected by a missing successor. The gaps are states never seen at all, which are mostly rare low sums and rare soft hands (for example, at 100 games many cells are empty).

Comparison at frequent and rare states (seed 11):

| state (sum, dealer, ace) | class | games | visits | model | MC | TD(0) |
| --- | --- | --- | --- | --- | --- | --- |
| (20, 10, 0) | frequent | 100 | 6 | 0.333 | 0.333 | 0.173 |
| (20, 10, 0) | frequent | 1000 | 60 | 0.467 | 0.467 | 0.511 |
| (20, 10, 0) | frequent | 10000 | 606 | 0.416 | 0.416 | 0.439 |
| (19, 10, 0) | frequent | 100 | 7 | -0.295 | -0.286 | -0.279 |
| (19, 10, 0) | frequent | 1000 | 61 | -0.665 | -0.689 | -0.775 |
| (19, 10, 0) | frequent | 10000 | 447 | -0.729 | -0.736 | -0.723 |
| (18, 10, 0) | frequent | 100 | 6 | -0.178 | 0.000 | -0.161 |
| (18, 10, 0) | frequent | 1000 | 43 | -0.647 | -0.581 | -0.819 |
| (18, 10, 0) | frequent | 10000 | 415 | -0.759 | -0.737 | -0.943 |
| (15, 10, 0) | frequent | 100 | 4 | -0.550 | -0.500 | -0.225 |
| (15, 10, 0) | frequent | 1000 | 42 | -0.676 | -0.667 | -0.813 |
| (15, 10, 0) | frequent | 10000 | 412 | -0.653 | -0.624 | -0.751 |
| (5, 4, 0) | rare | 100 |  | -- | -- | -- |
| (5, 4, 0) | rare | 1000 | 1 | -0.790 | -1.000 | -0.036 |
| (5, 4, 0) | rare | 10000 | 12 | -0.530 | -0.667 | -0.304 |
| (5, 6, 0) | rare | 100 |  | -- | -- | -- |
| (5, 6, 0) | rare | 1000 | 2 | -0.550 | 0.000 | -0.021 |
| (5, 6, 0) | rare | 10000 | 12 | -0.486 | -0.167 | -0.290 |
| (6, 6, 0) | rare | 100 |  | -- | -- | -- |
| (6, 6, 0) | rare | 1000 | 2 | -0.689 | 0.000 | -0.071 |
| (6, 6, 0) | rare | 10000 | 12 | -0.601 | -0.333 | -0.378 |
| (13, 2, 1) | rare | 100 |  | -- | -- | -- |
| (13, 2, 1) | rare | 1000 | 1 | -0.640 | -1.000 | -0.030 |
| (13, 2, 1) | rare | 10000 | 12 | -0.501 | -0.500 | -0.236 |


Average values over states with at least 200 visits at 10,000 games:

| seed | method | states with >= 200 visits | mean value over those states |
| --- | --- | --- | --- |
| 11 | mc | 10 | -0.3953 |
| 11 | model | 10 | -0.3863 |
| 11 | td0 | 10 | -0.4256 |
| 22 | mc | 11 | -0.2834 |
| 22 | model | 11 | -0.2812 |
| 22 | td0 | 11 | -0.3707 |
| 33 | mc | 10 | -0.3969 |
| 33 | model | 10 | -0.3991 |
| 33 | td0 | 10 | -0.3829 |

seed 11: mean |model - MC| = 0.0192, mean |TD - MC| = 0.1124 over 10 states with >= 200 visits
seed 22: mean |model - MC| = 0.0157, mean |TD - MC| = 0.1051 over 11 states with >= 200 visits
seed 33: mean |model - MC| = 0.0132, mean |TD - MC| = 0.0848 over 10 states with >= 200 visits


What the numbers show. At frequent states (such as 20 against a dealer 10) the three methods are close at 10,000 games, and the model-based and Monte Carlo values are nearly identical (mean gap about 0.01-0.02 per state), because both use the same large sample. TD(0) with a constant learning rate 0.1 stays noisier (mean gap to MC about 0.08-0.11): it keeps weighting the recent games more and bootstraps from neighbours that are themselves still moving. At rare states, estimates are poor and differ a lot between methods: with one or two visits, Monte Carlo gives the raw return (for example -1.0 or 0.0), TD(0) only moves a tenth of the way from the initial zero (for example -0.04 after one visit), and the model-based estimate blends the state's few samples with the better-known successors. With more games, the frequent states settle and all three methods approach each other; the rare states are still far from settled after 10,000 games. No exact reference is supplied, so I judge by agreement between methods and shrinking differences, not by error against the truth. The checkpoints use the same games in the same order, so differences at a checkpoint come from the methods, not from the data. The values are the value of the hit-below-20 baseline, which is a poor policy (mean reward about -0.35).

### Q-learning and baseline evaluation

Q-learning: 50,000 training games per seed, alpha 0.1, gamma 1.0, epsilon 0.2 and 0, then 10,000 frozen greedy evaluation games per policy, with the environment restarted with the same evaluation seed for each policy.

| Training seed | Policy / epsilon | Evaluation seed | Wins | Losses | Draws | Cut-offs | Mean reward |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 11 | baseline hit-below-20 | 1011 | 2962 | 6462 | 576 | 0 | -0.3500 |
| 11 | Q-learning epsilon 0.2 | 1011 | 4204 | 4894 | 902 | 0 | -0.0690 |
| 11 | Q-learning epsilon 0.0 | 1011 | 4102 | 4900 | 998 | 0 | -0.0798 |
| 22 | baseline hit-below-20 | 1022 | 2935 | 6481 | 584 | 0 | -0.3546 |
| 22 | Q-learning epsilon 0.2 | 1022 | 4209 | 4847 | 944 | 0 | -0.0638 |
| 22 | Q-learning epsilon 0.0 | 1022 | 4161 | 4909 | 930 | 0 | -0.0748 |
| 33 | baseline hit-below-20 | 1033 | 2950 | 6496 | 554 | 0 | -0.3546 |
| 33 | Q-learning epsilon 0.2 | 1033 | 4178 | 4941 | 881 | 0 | -0.0763 |
| 33 | Q-learning epsilon 0.0 | 1033 | 4227 | 4877 | 896 | 0 | -0.0650 |

No game hit the 100-action safety limit (cut-offs 0 in training and evaluation; `outputs/fixed-policy/cutoffs.csv` for the fixed-policy logs), so no game was excluded.

### Plots and learned policies

- Training curves (training games only, behaviour policy including exploration): `outputs/q-learning/training_curves.png`.
- Evaluation bars (frozen greedy policies, no exploration, no updates): `outputs/q-learning/evaluation_bars.png`.
- Q-values, visit counts per action and greedy action for each seed and epsilon: `outputs/q-learning/q_tables.csv`.
- Hit/stick policy tables, separately without and with usable ace: `outputs/q-learning/policy_tables.txt`.

### Explain your results

Which methods learn what. Model-based learning learns a model (transition probabilities and mean rewards) and then evaluates a given policy from it. Direct evaluation (Monte Carlo) and TD(0) learn state values V(s) for a given policy and do not choose actions. Q-learning learns action values Q(s,a) and chooses actions, so it does control. The first three evaluate the supplied hit-below-20 policy; only Q-learning improves a policy.

Terminal transitions. A terminal transition has no successor, so the target is just the reward (continuation 0). For Monte Carlo the return of the last step is its reward. Because gymnasium still returns an observation at game end, I replace it with END so that a stale observation (for example a bust sum of 25) is never used as a successor value.

Usable aces. Soft hands (usable ace) and hard hands with the same sum are different states. Soft hands cannot bust on a hit, so the learned policies hit more often on soft 17-19 than on hard hands, whereas hard 17 and above is mostly stick. The usable-ace tables for rare soft hands are noisy, though.

Exploration and limited visits. With epsilon 0.2 the training reward stays lower (about -0.135 in the last 10 blocks) because 20% of the actions are random; with epsilon 0 it is higher during training (about -0.065). Epsilon 0 still worked here for two reasons: rewards are negative on average, so untried zeros often look attractive, and random tie-breaking among zero values still tries both actions at first. But with epsilon 0 some pairs were never tried (16-21 state-action pairs with zero visits in the final tables), while with epsilon 0.2 almost every pair was tried (0 or 1 untried pairs). Rare states have few visits (at least 9 total visits per state in the final tables), so their greedy choices are noisy: for example hard 17 against a dealer 1, 7, 8 or 9 still shows "hit" in seed 11, which is not sensible play, and some policies stick on 4-8 in a few cells. These are limited-visit errors, not rules of the game.

Did Q-learning improve on the baseline? Yes, in all three seeds and both epsilons. The baseline's mean reward over 10,000 evaluation games was about -0.350 to -0.355; the learned policies were between -0.0638 and -0.0798. The wins went from about 2,950 to about 4,100-4,230 out of 10,000 and the losses dropped from about 6,460-6,500 to about 4,850-4,940. The baseline is weak: it keeps hitting on 18 and 19, which busts too often. The improvement is not a guarantee of finite training in general (all the learned means are still negative: the dealer has an edge in Blackjack with these rules). The difference between epsilon 0.2 and epsilon 0 (mean of three seeds about -0.0697 against -0.0732) is smaller than the seed-to-seed spread, so I cannot say that one epsilon is better from three seeds; with 10,000 evaluation games, one standard error of the mean reward is about 0.01. There were no seeds where Q-learning failed to beat the baseline.
