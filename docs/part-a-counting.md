# Part A — How many states and actions?

All numbers below were also recomputed by `python src/counting.py` (output in `outputs/part-a-checks.txt`).

## Words first: states, actions, rewards, termination

A **state** is the information the learner conditions its decision on. In Blackjack the learner sees (player sum, dealer showing card, usable ace). An **action** is a choice available at a decision point: stick (0) or hit (1). A **reward** is the number the environment returns after an action: +1 win, -1 loss, 0 draw, and 0 for a hit that does not bust. **Termination** happens when the game is resolved: after a stick (dealer plays out, result known) or after a bust. After termination there is no next decision, so the continuation value is 0; that is why the learners use the END marker.

The usable-ace flag must be part of the state because the same sum means different things. Soft 17 (ace counted as 11) cannot bust on the next hit, because any card turns the ace into 1. Hard 17 busts on any card of value 5 or more. The two have different transition probabilities and different best actions, so a table indexed by sum alone would mix two different situations into one entry. The paper history shows it: state C (17, usable) goes to D (17, not usable) on a ten without the sum changing.

## 1. Blackjack

Representation: decision observation (player sum, dealer showing, usable ace) with sums 12-21, dealer card 1-10 (1 = ace), flag yes/no.

- Observation entries: 10 sums x 10 dealer cards x 2 flags = **200**. Exact for this restricted representation.
- Action labels: **2** (stick, hit). Q-table entries: 200 x 2 = **400**. Exact for this restricted representation.
- This count is **not** the whole environment. It leaves out decision observations with sums below 12 (4-11), the terminal marker, the dealer's phase, the dealer's hidden card and the card sequence. It counts only part of the state space. For reference, Gymnasium's declared observation space is 32 x 11 x 2 = 704 entries, an upper bound that includes impossible combinations.
- Two different card situations with the same observation: player holds 10 + 8, dealer shows 6 with hidden 10; or player holds 9 + 9, dealer shows 6 with hidden 5. Both give observation (18, 6, no) but the real situations differ (different player cards, different dealer hidden card).
- The learner must not receive the hidden card: a real player does not know it, so a policy that used it could not be played at a real table, and the problem would become a different, easier one. The learned values would also not mean what the observation-based problem means.

## 2. Durak (two players, 36 cards, no transfers)

- Possible six-card hands: C(36,6) = 36·35·34·33·32·31 / 6! = **1,947,792**. Exact count of unordered hands. Order is ignored because a hand is a set: holding the same cards in a different order changes neither the legal moves nor the outcome. A hand alone is **not** enough to describe a game state; you also need the trump, table, stock, discard pile, opponent's hand, phase and whose turn it is.
- Opponent hands consistent with what I know: I know my 6 cards and the exposed trump card, so 7 cards are known and 36 - 7 = 29 are unknown. The opponent holds 6 of them: C(29,6) = **475,020** candidate hands (exact for those observations). This is not the count of full hidden states: the remaining 23 unknown cards sit in the stock in some order, and the order decides what is drawn later. If I additionally assume the exposed trump is the bottom card of the stock and order matters, the hidden configurations would be C(29,6) x 23! = 475,020 x 25,852,016,738,884,976,640,000. I present that only as a conditional count under that assumption, not as a count of reachable game states.
- Legal opening actions with six distinct cards: **6** (play any one of them).
- Concrete defence: trumps are hearts, attack is 10♣. Same suit and higher: A♣ (6♣ and 9♣ are lower). Trump against a non-trump attack: 7♥ and Q♥. 8♠ cannot defend. Legal actions: A♣, 7♥, Q♥ and pick up = **4**.
- A full simulator state stores: both hands, attack/defence pairs on the table, trump suit and exposed trump card, stock (with order), discard pile, phase (attack, defence, throw-in, end of bout) and whose turn it is and who attacks. The player observes: own hand, table pairs, trump, discard pile, stock size and opponent's hand size. The same visible table can hide different opponent hands, and different hidden hands lead to different future outcomes, so this is partially observed.
- I do not claim a single number for all reachable Durak states. The hand counts above are only components of that larger problem.

## 3. Tic-tac-toe

- Board encodings: each of 9 squares is empty, X or O: 3^9 = **19,683** (count of encodings). This is **not** the number of legally reachable positions (which is 5,478 by a breadth-first check in the script). Reasons: (1) piece counts must satisfy #X = #O or #X = #O + 1, so boards like nine X are impossible (only 6,046 encodings pass that count test); (2) play stops at the first win, so boards with two different winners, or with moves after a win, are not reachable; the winner's piece count must also be consistent.
- Action labels: 9 (one per square). With the player attached, an implementation could use 18 labels, but 9 are enough because the turn is determined by the board.
- Position X O X / . O . / . . . : X has 2, O has 2, equal counts so it is **X's turn** (X moves first). Empty squares (numbered 1-9 row by row): 4, 6, 7, 8, 9, so **5 legal placements**.
- Board contents determine the turn in a legal game (#X = #O means X to move, #X = #O + 1 means O to move). Multiplying every encoding by 2 would not count legal states: half of those pairs have the wrong player to move, many encodings are unreachable, and terminal boards have no player to move.

## 4. Small Nim (piles 2, 3, 4)

- Pile configurations within the starting limits: (2+1)(3+1)(4+1) = **60**. With one of two players to move: 60 x 2 = **120**. This is an encoding count, not a reachable-state count: from the specified start (2,3,4) with a fixed starting player, the player to move is tied to the number of moves made, and the start position itself cannot occur with the other player to move. By a reachability check, 112 of the 120 pairs can occur; also the terminal (0,0,0) has no move to make.
- Actions as (pile, number removed): at (2,3,4): (1,1), (1,2), (2,1), (2,2), (2,3), (3,1), (3,2), (3,3), (3,4) = **9**. At (0,1,2): (2,1), (3,1), (3,2) = **3**. At the terminal position (0,0,0): **0**.
- "Choose a pile" alone is incomplete because the move also needs how many stones to take; the same pile with different amounts gives different next positions. If piles were unlabeled, positions that differ only by swapping piles would merge (the state becomes a multiset: 28 sorted pile multisets are reachable by shrinking (2,3,4)), and moves on equal-sized piles would be duplicates. At (2,3,4) and (0,1,2) all piles are different, so the action counts 9 and 3 stay the same.

## Comparison table

| Game | Representation | State-count formula | Type of count | Action representation | Legal actions in the example | Hidden information |
| --- | --- | --- | --- | --- | --- | --- |
| Blackjack | (sum 12-21, dealer 1-10, usable ace) | 10 x 10 x 2 = 200 (Q: 200 x 2 = 400) | exact for the restricted representation; part of the full state | 2 labels: stick, hit | 2 at any decision observation | dealer's hidden card, future cards |
| Durak | one player's hand | C(36,6) = 1,947,792; opponent hands C(29,6) = 475,020 | components only; exact for hands, not a total state count | elementary moves: play a card, pick up, end attack | 6 openings; 4 defences in the example (A♣, 7♥, Q♥, pick up) | opponent's hand, stock order |
| Tic-tac-toe | 3x3 board, each square empty/X/O | 3^9 = 19,683 | encoding count; reachable legal positions are fewer (5,478) | 9 square labels | 5 in the example | none |
| Nim (2,3,4) | pile sizes, optionally with player to move | 60 configurations; 120 with player | encoding counts; not all reachable | (pile, number removed) | 9 at (2,3,4); 3 at (0,1,2); 0 at terminal | none |

Durak would need by far the largest Q-table: the hidden opponent hand and stock order blow up the underlying situation, and the many card-play actions multiply the table. Tic-tac-toe is moderate (thousands of positions x 9 labels), Nim is small, and the restricted Blackjack table is tiny (400 entries). The number of action labels need not equal the number of legal actions now: a label such as "play square 5" or "remove 3 from pile 3" exists in the table, but is illegal when the square is taken or the pile has fewer stones. The table needs an entry for each label, while the agent may only choose among the currently legal ones.
