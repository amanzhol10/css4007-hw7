# Part B — Four methods on paper

Histories (dealer shows 6 throughout). States: A = (18, no ace), B = (20, no ace), C = (17, usable ace), D = (17, no ace), E = (21, no ace). Fixed policy: hit below 20, stick at 20 or 21, so the policy acts as hit at A, C, D and stick at B, E. gamma = 1, alpha = 0.1.

| Game | Step | State | Action | Next | Reward |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | A | hit | B | 0 |
| 1 | 2 | B | stick | END | +1 |
| 2 | 1 | A | hit | END | -1 |
| 3 | 1 | C | hit | D | 0 |
| 3 | 2 | D | hit | E | 0 |
| 3 | 3 | E | stick | END | 0 |
| 4 | 1 | A | hit | B | 0 |
| 4 | 2 | B | stick | END | -1 |

## 1. Model-based learning

Rules: n(s,a) = number of times a was taken in s. n(s,a,s') = number of times it led to s'. P(s'|s,a) = n(s,a,s') / n(s,a). R(s,a,s') = (sum of rewards observed for that triple) / n(s,a,s').

Counts:
- (A, hit): games 1, 2, 4, so n = 3. Outcomes: B twice (games 1 and 4, reward 0 each), END once (game 2, reward -1).
- (B, stick): games 1 and 4, so n = 2. Both go to END, rewards +1 and -1.
- (C, hit): n = 1, to D, reward 0.
- (D, hit): n = 1, to E, reward 0.
- (E, stick): n = 1, to END, reward 0.

Probabilities and rewards:

| Triple | n(s,a,s') | n(s,a) | P | Reward sum | Mean reward |
| --- | --- | --- | --- | --- | --- |
| (A, hit, B) | 2 | 3 | 2/3 | 0 + 0 = 0 | 0 / 2 = 0 |
| (A, hit, END) | 1 | 3 | 1/3 | -1 | -1 / 1 = -1 |
| (B, stick, END) | 2 | 2 | 1 | +1 + (-1) = 0 | 0 / 2 = 0 |
| (C, hit, D) | 1 | 1 | 1 | 0 | 0 |
| (D, hit, E) | 1 | 1 | 1 | 0 | 0 |
| (E, stick, END) | 1 | 1 | 1 | 0 | 0 |

Unobserved pairs: (A, stick), (B, hit), (C, stick), (D, stick), (E, hit).

Policy evaluation with V0 = 0 for all states and V(END) = 0. Update: V_{k+1}(s) = sum over s' of P(s'|s,pi(s)) [R(s,pi(s),s') + V_k(s')], using only the previous sweep.

Sweep 1 (from V0 = 0):
- V1(A) = (2/3)(0 + V0(B)) + (1/3)(-1 + 0) = (2/3)(0) - 1/3 = -1/3
- V1(B) = 1 · (mean reward 0 + 0) = 0
- V1(C) = 1 · (0 + V0(D)) = 0
- V1(D) = 1 · (0 + V0(E)) = 0
- V1(E) = 1 · (0 + 0) = 0

Sweep 2 (from V1):
- V2(A) = (2/3)(0 + V1(B)) + (1/3)(-1) = (2/3)(0) - 1/3 = -1/3
- V2(B) = 0
- V2(C) = 0 + V1(D) = 0
- V2(D) = 0 + V1(E) = 0
- V2(E) = 0

| State | V0 | V1 | V2 |
| --- | --- | --- | --- |
| A | 0 | -1/3 | -1/3 |
| B | 0 | 0 | 0 |
| C | 0 | 0 | 0 |
| D | 0 | 0 | 0 |
| E | 0 | 0 | 0 |

Why sample probabilities need not match true game probabilities: the model is built from only four games. For example, hitting at 18 busts with a probability that depends on the cards that may be drawn (here 4-10 and face cards bust, which is far more than 1/3 of the draws), but the sample has one bust in three hits. Small samples give noisy frequencies, and the model treats those frequencies as the truth. B's mean reward of 0 averages one win and one loss from only two games.

## 2. Direct evaluation (every-visit Monte Carlo)

Rule: for each nonterminal visit, G = sum of rewards from that step to the end of the game (gamma = 1). V(s) = average of the returns of all visits to s.

| Game | Step | State | Rewards from this step on | Return G |
| --- | --- | --- | --- | --- |
| 1 | 1 | A | 0 + 1 | +1 |
| 1 | 2 | B | +1 | +1 |
| 2 | 1 | A | -1 | -1 |
| 3 | 1 | C | 0 + 0 + 0 | 0 |
| 3 | 2 | D | 0 + 0 | 0 |
| 3 | 3 | E | 0 | 0 |
| 4 | 1 | A | 0 + (-1) | -1 |
| 4 | 2 | B | -1 | -1 |

| State | Returns | N | Sum | Average |
| --- | --- | --- | --- | --- |
| A | +1, -1, -1 | 3 | -1 | -1/3 |
| B | +1, -1 | 2 | 0 | 0 |
| C | 0 | 1 | 0 | 0 |
| D | 0 | 1 | 0 | 0 |
| E | 0 | 1 | 0 | 0 |

## 3. TD(0)

Rule: V(s) <- V(s) + alpha [ r + V(s') - V(s) ], with V(END) = 0 and alpha = 0.1. Start with all V = 0, keep values between games and between passes. "Target" means r + V(s').

Pass 1:

| # | Game | Transition | Old V(s) | r | V(s') | Target | New V(s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | A -> B | 0 | 0 | 0 | 0 | 0 + 0.1(0 - 0) = 0 |
| 2 | 1 | B -> END | 0 | +1 | 0 | 1 | 0 + 0.1(1 - 0) = 0.1 |
| 3 | 2 | A -> END | 0 | -1 | 0 | -1 | 0 + 0.1(-1 - 0) = -0.1 |
| 4 | 3 | C -> D | 0 | 0 | 0 | 0 | 0 |
| 5 | 3 | D -> E | 0 | 0 | 0 | 0 | 0 |
| 6 | 3 | E -> END | 0 | 0 | 0 | 0 | 0 |
| 7 | 4 | A -> B | -0.1 | 0 | 0.1 | 0.1 | -0.1 + 0.1(0.1 + 0.1) = -0.08 |
| 8 | 4 | B -> END | 0.1 | -1 | 0 | -1 | 0.1 + 0.1(-1 - 0.1) = -0.01 |

Pass 2 (no reset):

| # | Game | Transition | Old V(s) | r | V(s') | Target | New V(s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | 1 | A -> B | -0.08 | 0 | -0.01 | -0.01 | -0.08 + 0.1(-0.01 + 0.08) = -0.073 |
| 10 | 1 | B -> END | -0.01 | +1 | 0 | 1 | -0.01 + 0.1(1 + 0.01) = 0.091 |
| 11 | 2 | A -> END | -0.073 | -1 | 0 | -1 | -0.073 + 0.1(-1 + 0.073) = -0.1657 |
| 12 | 3 | C -> D | 0 | 0 | 0 | 0 | 0 |
| 13 | 3 | D -> E | 0 | 0 | 0 | 0 | 0 |
| 14 | 3 | E -> END | 0 | 0 | 0 | 0 | 0 |
| 15 | 4 | A -> B | -0.1657 | 0 | 0.091 | 0.091 | -0.1657 + 0.1(0.091 + 0.1657) = -0.14003 |
| 16 | 4 | B -> END | 0.091 | -1 | 0 | -1 | 0.091 + 0.1(-1 - 0.091) = -0.0181 |

Final TD(0) values: A = -0.14003, B = -0.0181, C = 0, D = 0, E = 0.

## 4. Q-learning

Rule: Q(s,a) <- Q(s,a) + alpha [ r + max over a' of Q(s',a') - Q(s,a) ], max over both hit and stick (unobserved actions are 0), terminal continuation 0. Fresh Q = 0 for all pairs, same four games, two passes.

Pass 1:

| # | Game | Pair | Old Q | r | max Q(s') | Target | New Q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | (A, hit) | 0 | 0 | max(Q(B,stick), Q(B,hit)) = 0 | 0 | 0 |
| 2 | 1 | (B, stick) | 0 | +1 | 0 | 1 | 0.1 |
| 3 | 2 | (A, hit) | 0 | -1 | 0 | -1 | -0.1 |
| 4 | 3 | (C, hit) | 0 | 0 | max Q(D) = 0 | 0 | 0 |
| 5 | 3 | (D, hit) | 0 | 0 | max Q(E) = 0 | 0 | 0 |
| 6 | 3 | (E, stick) | 0 | 0 | 0 | 0 | 0 |
| 7 | 4 | (A, hit) | -0.1 | 0 | max(0.1, 0) = 0.1 | 0.1 | -0.1 + 0.1(0.1 + 0.1) = -0.08 |
| 8 | 4 | (B, stick) | 0.1 | -1 | 0 | -1 | 0.1 + 0.1(-1 - 0.1) = -0.01 |

Pass 2:

| # | Game | Pair | Old Q | r | max Q(s') | Target | New Q |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | 1 | (A, hit) | -0.08 | 0 | max(Q(B,stick) = -0.01, Q(B,hit) = 0) = 0 | 0 | -0.08 + 0.1(0 + 0.08) = -0.072 |
| 10 | 1 | (B, stick) | -0.01 | +1 | 0 | 1 | -0.01 + 0.1(1 + 0.01) = 0.091 |
| 11 | 2 | (A, hit) | -0.072 | -1 | 0 | -1 | -0.072 + 0.1(-1 + 0.072) = -0.1648 |
| 12 | 3 | (C, hit) | 0 | 0 | 0 | 0 | 0 |
| 13 | 3 | (D, hit) | 0 | 0 | 0 | 0 | 0 |
| 14 | 3 | (E, stick) | 0 | 0 | 0 | 0 | 0 |
| 15 | 4 | (A, hit) | -0.1648 | 0 | max(0.091, 0) = 0.091 | 0.091 | -0.1648 + 0.1(0.091 + 0.1648) = -0.13922 |
| 16 | 4 | (B, stick) | 0.091 | -1 | 0 | -1 | 0.091 + 0.1(-1 - 0.091) = -0.0181 |

Final Q-table:

| State | Q(stick) | Q(hit) | Greedy |
| --- | --- | --- | --- |
| A | 0 (untried) | -0.13922 | stick (but only because the untried 0 beats a negative estimate) |
| B | -0.0181 | 0 (untried) | hit (same reason) |
| C | 0 (untried) | 0 | tie |
| D | 0 (untried) | 0 | tie |
| E | 0 | 0 (untried) | tie |

Why an untried action's zero does not show it is good: 0 is just the initial value, not an observation. Nothing has been learned about that action. In Blackjack, hitting at B = 20 would usually bust, yet its estimate stays 0 and looks better than the -0.0181 for sticking. The greedy choice at A (stick) rests on a real negative value for hit versus an unmeasured zero for stick.

## 5. Why the four final tables differ

| State | Model (V2) | MC | TD(0) after 2 passes | Q-learning, V = max Q |
| --- | --- | --- | --- | --- |
| A | -0.3333 | -0.3333 | -0.14003 | max(0, -0.13922) = 0 |
| B | 0 | 0 | -0.0181 | max(-0.0181, 0) = 0 |
| C | 0 | 0 | 0 | 0 |
| D | 0 | 0 | 0 | 0 |
| E | 0 | 0 | 0 | 0 |

They differ because: the model-based and Monte Carlo methods compute exact averages of the data (A = -1/3 in both), while TD and Q-learning move only a tenth of the way to the target at each update, so after 16 updates they are still far from the averages (their A is about -0.14, not -0.33). TD bootstraps from the current guess of the next state, which is itself noisy. Q-learning's max includes the untried action's zero, which raises the target and makes its table disagree with TD. The methods also process the data different numbers of times (the model: two sweeps on counts, MC: one pass, TD and Q: two passes), and only four games are available. Replaying fixed histories checks the arithmetic of the updates. It does not test action selection or exploration, because the actions were given, not chosen.
