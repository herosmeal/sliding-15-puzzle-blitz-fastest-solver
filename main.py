"""Sliding 15-Puzzle Blitz: fewest moves for each board in the input file.

Method: iterative-deepening A* (IDA*), an exact search: the bound starts
at the heuristic value of the start board and rises to the smallest
f = g + h that exceeded it, round after round, until the solved board is
reached; that depth is the fewest possible number of moves.

The heuristic is an additive pattern database. The 15 tiles are split
into three disjoint groups of five, (1..5), (6..10) and (11..15). For
each group a table, built beforehand and shipped in tables.txt, gives
the fewest moves of that group's tiles needed to bring them home,
counting a move only when a tile of the group slides (the other tiles
are indistinguishable and the blank travels through them for free).
Every move slides a tile of exactly one group, so the three group
values add up to a lower bound on the true number of moves.

Each table is indexed by the packed positions of the group's five tiles
(4 bits each) followed by the blank cell, and stores half the excess of
the group value over the group's Manhattan distance (the excess is
always even), so the heuristic is the board's Manhattan distance plus
twice the sum of the three residuals read. tables.txt holds the three
tables concatenated, lzma-compressed and base85-encoded as text. Only
the moved tile's group changes its residual when a tile slides: for the
other groups the blank merely travelled through a foreign tile, a free
move in their abstraction, so their values stay the same.

Input: the single file in /input, holding 1 to 14 boards back to back,
four lines of four numbers each (0 is the blank). Output:
/output/<id>.out with one line per board, the fewest moves solving it.
"""

import base64
import lzma
import os
import sys

sys.setrecursionlimit(10000)

# Transitions per blank cell: (cell the tile comes from, its bit shift,
# the blank's bit shift). A board is packed as 16 nibbles, cell i at
# bits 4*i.
TRANS = []
for _b in range(16):
    _r, _c = divmod(_b, 4)
    _lst = []
    for _cell in (_b - 4 if _r > 0 else -1, _b - 1 if _c > 0 else -1,
                  _b + 1 if _c < 3 else -1, _b + 4 if _r < 3 else -1):
        if _cell >= 0:
            _lst.append((_cell, 4 * _cell, 4 * _b))
    TRANS.append(tuple(_lst))
TRANS = tuple(TRANS)

GOAL = 0
for _i in range(15):
    GOAL |= (_i + 1) << (4 * _i)

# Group of each tile and the bit shift of its position inside the
# group's packed base (slot 0 in the top nibble).
GRP = [0] * 16
SH = [0] * 16
for _t in range(1, 16):
    GRP[_t] = (_t - 1) // 5
    SH[_t] = 16 - 4 * ((_t - 1) % 5)

# MD[tile * 16 + cell]: Manhattan distance of tile from its home cell.
# DELTA[tile * 256 + from_cell * 16 + to_cell]: change in that distance
# when the tile slides from one cell to the other.
MD = [0] * 256
DELTA = [0] * 4096
for _t in range(1, 16):
    _gr, _gc = divmod(_t - 1, 4)
    for _c in range(16):
        _r, _col = divmod(_c, 4)
        MD[_t * 16 + _c] = abs(_r - _gr) + abs(_col - _gc)
    for _a in range(16):
        for _b in range(16):
            DELTA[_t * 256 + _a * 16 + _b] = MD[_t * 16 + _b] - MD[_t * 16 + _a]

TABLE_SIZE = 1 << 24  # (packed positions of 5 tiles) x (blank cell)


def load_tables():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "tables.txt")
    with open(path, "rb") as fh:
        raw = lzma.decompress(base64.b85decode(b"".join(fh.read().split())))
    return (raw[:TABLE_SIZE],
            raw[TABLE_SIZE:2 * TABLE_SIZE],
            raw[2 * TABLE_SIZE:3 * TABLE_SIZE])


def solve(board, tables):
    """Fewest moves solving board (a list of 16 ints, 0 = blank)."""
    pos = [0] * 16
    packed = 0
    md = 0
    for cell, tile in enumerate(board):
        pos[tile] = cell
        packed |= tile << (4 * cell)
        if tile:
            md += MD[tile * 16 + cell]
    if packed == GOAL:
        return 0
    blank = pos[0]
    bases = []
    res = []
    for gi in range(3):
        base = 0
        for slot in range(5):
            base = (base << 4) | pos[gi * 5 + slot + 1]
        bases.append(base)
        res.append(tables[gi][(base << 4) | blank])
    res_sum = res[0] + res[1] + res[2]
    h0 = md + 2 * res_sum
    bound = h0
    t0, t1, t2 = tables
    trans = TRANS
    grp_of = GRP
    sh_of = SH
    delta = DELTA
    goal = GOAL

    # Depth-first search within one bound. Returns -depth-1 when the
    # goal is reached at that depth, else the smallest f that exceeded
    # the bound (the next bound). Arguments carry, per group, the packed
    # tile positions and the table residual, plus the board's Manhattan
    # distance and heuristic value, all updated incrementally per move.
    def dfs(cur, blank, prev, g, bound,
            b0, b1, b2, r0, r1, r2, md, res_sum, h):
        if cur == goal:
            return -g - 1
        nxt = 1 << 30
        ng = g + 1
        for cell, sc, sb in trans[blank]:
            # Never undo the previous slide: an optimal solution contains
            # no such 2-cycle, so pruning it loses nothing.
            if cell == prev:
                continue
            tile = (cur >> sc) & 15
            child = cur + (tile << sb) - (tile << sc)
            nmd = md + delta[tile * 256 + cell * 16 + blank]
            grp = grp_of[tile]
            sh = sh_of[tile]
            if grp == 0:
                nb = b0 + ((blank - cell) << sh)
                nr = t0[(nb << 4) | cell]
                nrs = res_sum - r0 + nr
                nh = nmd + 2 * nrs
                f = ng + nh
                if f <= bound:
                    r = dfs(child, cell, blank, ng, bound,
                            nb, b1, b2, nr, r1, r2, nmd, nrs, nh)
                    if r < 0:
                        return r
                    if r < nxt:
                        nxt = r
                elif f < nxt:
                    nxt = f
            elif grp == 1:
                nb = b1 + ((blank - cell) << sh)
                nr = t1[(nb << 4) | cell]
                nrs = res_sum - r1 + nr
                nh = nmd + 2 * nrs
                f = ng + nh
                if f <= bound:
                    r = dfs(child, cell, blank, ng, bound,
                            b0, nb, b2, r0, nr, r2, nmd, nrs, nh)
                    if r < 0:
                        return r
                    if r < nxt:
                        nxt = r
                elif f < nxt:
                    nxt = f
            else:
                nb = b2 + ((blank - cell) << sh)
                nr = t2[(nb << 4) | cell]
                nrs = res_sum - r2 + nr
                nh = nmd + 2 * nrs
                f = ng + nh
                if f <= bound:
                    r = dfs(child, cell, blank, ng, bound,
                            b0, b1, nb, r0, r1, nr, nmd, nrs, nh)
                    if r < 0:
                        return r
                    if r < nxt:
                        nxt = r
                elif f < nxt:
                    nxt = f
        return nxt

    while True:
        r = dfs(packed, blank, -1, 0, bound,
                bases[0], bases[1], bases[2],
                res[0], res[1], res[2], md, res_sum, h0)
        if r < 0:
            return -r - 1
        bound = r


def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        names = sorted(os.listdir("/input"))
        in_path = os.path.join("/input", names[0])
        out_path = os.path.join("/output", names[0][:-3] + ".out"
                                if names[0].endswith(".in")
                                else names[0] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        numbers = [int(tok) for tok in fh.read().split()]
    tables = load_tables()
    answers = []
    for i in range(0, len(numbers), 16):
        answers.append(str(solve(numbers[i:i + 16], tables)))
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
