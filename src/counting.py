from itertools import product
from math import comb, factorial
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINES = []


def out(text):
    LINES.append(text)
    print(text)


def winner(b):
    lines = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
    for i, j, k in lines:
        if b[i] != "." and b[i] == b[j] == b[k]:
            return b[i]
    return None


def reachable_ttt():
    start = "." * 9
    seen = {start}
    frontier = [start]
    while frontier:
        nxt = []
        for b in frontier:
            if winner(b) or "." not in b:
                continue
            player = "X" if b.count("X") == b.count("O") else "O"
            for i in range(9):
                if b[i] == ".":
                    nb = b[:i] + player + b[i + 1:]
                    if nb not in seen:
                        seen.add(nb)
                        nxt.append(nb)
        frontier = nxt
    return seen


def main():
    out(f"Blackjack restricted table: 10 * 10 * 2 = {10 * 10 * 2}; Q entries = {10 * 10 * 2 * 2}")
    out(f"Gymnasium declared observation space bound: 32 * 11 * 2 = {32 * 11 * 2}")
    out(f"Durak hands C(36,6) = {comb(36, 6)}")
    out(f"Durak opponent hands C(29,6) = {comb(29, 6)}")
    out(f"Durak remaining stock orderings of 23 unknown cards: 23! = {factorial(23)}")
    out(f"Durak hidden configurations given the observations: C(29,6) * 23! = {comb(29, 6) * factorial(23)}")
    suits = {"C": "clubs", "H": "hearts", "S": "spades"}
    ranks = {"6": 6, "7": 7, "8": 8, "9": 9, "10": 10, "J": 11, "Q": 12, "K": 13, "A": 14}
    hand = [("6", "C"), ("9", "C"), ("A", "C"), ("7", "H"), ("Q", "H"), ("8", "S")]
    attack = ("10", "C")
    trump = "H"
    legal = [c for c in hand if (c[1] == attack[1] and ranks[c[0]] > ranks[attack[0]]) or (c[1] == trump and attack[1] != trump)]
    out(f"Durak defence cards against 10C with hearts trump: {legal}; with pick-up: {len(legal) + 1}")
    out(f"Tic-tac-toe encodings 3^9 = {3 ** 9}")
    reach = reachable_ttt()
    out(f"Tic-tac-toe reachable legal positions (BFS, stop at first win) = {len(reach)}")
    all_boards = ["".join(p) for p in product(".XO", repeat=9)]
    plausible = [b for b in all_boards if b.count("X") - b.count("O") in (0, 1)]
    out(f"Boards with X count equal to O count or one more: {len(plausible)}")
    board = "XOX" + ".O." + "..."
    empty = [i + 1 for i, c in enumerate(board) if c == "."]
    out(f"Example board X={board.count('X')} O={board.count('O')}, turn = {'X' if board.count('X') == board.count('O') else 'O'}, legal squares {empty}, count {len(empty)}")
    out(f"Nim configurations (2+1)(3+1)(4+1) = {3 * 4 * 5}; with player to move = {3 * 4 * 5 * 2}")
    def nim_moves(p):
        return [(i + 1, k) for i, n in enumerate(p) for k in range(1, n + 1)]
    out(f"Nim moves at (2,3,4): {nim_moves((2, 3, 4))} count {len(nim_moves((2, 3, 4)))}")
    out(f"Nim moves at (0,1,2): {nim_moves((0, 1, 2))} count {len(nim_moves((0, 1, 2)))}")
    out(f"Nim moves at (0,0,0): {nim_moves((0, 0, 0))} count {len(nim_moves((0, 0, 0)))}")
    sorted_ok = [(a, b, c) for a in range(5) for b in range(a, 5) for c in range(b, 5) if a <= 2 and b <= 3 and c <= 4]
    out(f"Nim unordered (sorted) pile multisets reachable by shrinking (2,3,4): {len(sorted_ok)}")
    def reach_nim(start):
        seen = {start}
        stack = [start]
        while stack:
            p = stack.pop()
            for i in range(3):
                for k in range(1, p[i] + 1):
                    q = list(p)
                    q[i] -= k
                    q = tuple(q)
                    if q not in seen:
                        seen.add(q)
                        stack.append(q)
        return seen
    r = reach_nim((2, 3, 4))
    out(f"Nim labelled configurations reachable from (2,3,4): {len(r)}")
    parity = {}
    def explore(p, moves, seen):
        if (p, moves % 2) in seen:
            return
        seen.add((p, moves % 2))
        for i in range(3):
            for k in range(1, p[i] + 1):
                q = list(p)
                q[i] -= k
                explore(tuple(q), moves + 1, seen)
    seen = set()
    explore((2, 3, 4), 0, seen)
    out(f"Nim (configuration, player-to-move) pairs reachable from (2,3,4) with starting player fixed: {len(seen)} of {3 * 4 * 5 * 2}")
    (ROOT / "outputs" / "part-a-checks.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
