"""Word rules of the two-copy cloning game. PROOF.md, section 2, derives every rule used here.

Question   x = 2*x1 + x2, a number from 0 to 3.
Letter     16*x + 4*i + j: the move "Pauli i on copy 1 and Pauli j on copy 2" at question x.
           0, 1, 2, 3 stand for I, X, Y, Z. The last four bits, 4*i + j, are called the mask.
Word       a tuple of letters of one player.
Row        (x, a, b): the vector A(a) B(b) g_x, for a word a of Alice and a word b of Bob.
Moment     Re <g_x, A(a) B(b) g_y>, averaged over the 144 symmetries of the game.

The rules give each inner product of two rows as a sign times a named moment, or as zero.
"""
from functools import lru_cache

ALICE, BOB = 0, 1


def _held(player, x):
    """Mask of the copies whose tested qubit this player holds at question x (Alice at bit 0, Bob at bit 1)."""
    return 12 * (x >> 1 == player) + 3 * (x & 1 == player)


def _anticommute(u, v):
    """Two Paulis on one qubit anticommute when they differ and neither is I. Two such copies cancel."""
    copy1 = 0 != u >> 2 != v >> 2 != 0
    copy2 = 0 != u & 3 != v & 3 != 0
    return copy1 != copy2


HELD = [[_held(player, x) for x in range(4)] for player in (ALICE, BOB)]
SIGN = [[-1 if _anticommute(u, v) else 1 for v in range(16)] for u in range(16)]


def is_row(row):
    """A move may only touch copies whose tested qubit the player holds."""
    x, a, b = row
    return x in range(4) and all(
        0 <= letter < 64 and letter & 15 and letter & 15 & ~HELD[player][letter >> 4] == 0
        for player, word in ((ALICE, a), (BOB, b)) for letter in word)


@lru_cache(maxsize=None)
def total(word):
    """Mask of the product of all Paulis in a word."""
    mask = 0
    for letter in word:
        mask ^= letter & 15
    return mask


@lru_cache(maxsize=1 << 18)
def shorten(word):
    """Multiply neighbours that belong to the same question. Their phases cancel, so only the masks matter."""
    done = []
    for letter in word:
        while letter & 15 and done and done[-1] >> 4 == letter >> 4:
            letter ^= done.pop() & 15
        if letter & 15:
            done.append(letter)
    return tuple(done)


# ---- symmetries of the game, acting on words and rows

def rename_axes(word, copy, new):
    """Rename the axes X, Y, Z of one copy. new[i] is the new name of Pauli i."""
    if copy == 0:
        return tuple(letter & 51 | new[letter >> 2 & 3] << 2 for letter in word)
    return tuple(letter & 60 | new[letter & 3] for letter in word)


def swap_bits(x):
    return x >> 1 | (x & 1) << 1


def swap_copies(word):
    return tuple(swap_bits(letter >> 4) << 4 | (letter & 3) << 2 | letter >> 2 & 3 for letter in word)


def swap_players(word):
    """The other player's word: every question x becomes 3 - x."""
    return tuple(letter ^ 48 for letter in word)


def row_symmetries():
    """Six symmetries that generate the group of order 144. Each maps a row to (new row, sign)."""
    xy, yz = (0, 2, 1, 3), (0, 1, 3, 2)

    def renamed(copy, new):
        return lambda row: ((row[0], rename_axes(row[1], copy, new), rename_axes(row[2], copy, new)), 1)

    def copies(row):
        return (swap_bits(row[0]), swap_copies(row[1]), swap_copies(row[2])), 1

    def players(row):
        x, a, b = row
        return (3 - x, swap_players(b), swap_players(a)), SIGN[total(a)][total(b)]

    return [renamed(0, xy), renamed(0, yz), renamed(1, xy), renamed(1, yz), copies, players]


# ---- names of moments

@lru_cache(maxsize=1 << 18)
def _by_first_use(axes):
    """Read the axes of one copy along a word pair, numbered in the order in which they first appear, as a base 4 number."""
    names, number = {0: 0}, 0
    for axis in axes:
        number = 4 * number + names.setdefault(axis, len(names))
    return number


@lru_cache(maxsize=1 << 18)
def _name(x, y, a, b):
    """One name for all moments that the symmetries and complex conjugation make equal, and the sign between them.

    A word pair is read as three layers of base 4 digits: questions, axes on copy 1, axes on copy 2.
    The name is the smallest code over the 8 ways to swap players, swap copies and reverse. Renaming axes is
    settled by numbering them by first use. If the smallest code is reached with both signs, the moment is zero.
    """
    if len(a) + len(b) > 8:
        raise ValueError('word too long for a 64-bit name')
    flip, best, sign = SIGN[total(a)][total(b)], None, 0
    for players in (False, True):
        if players:
            x, y, a, b = 3 - x, 3 - y, swap_players(b), swap_players(a)
        for backwards in (False, True):
            if backwards:
                start, end, first, second = y, x, a[::-1], b[::-1]
            else:
                start, end, first, second = x, y, a, b
            word = first + second
            size = 2 * len(word)
            layer1 = _by_first_use(tuple([letter >> 2 & 3 for letter in word]))
            layer2 = _by_first_use(tuple([letter & 3 for letter in word]))
            here = flip if players != backwards else 1
            head = (len(first) << 4 | len(second)) << size
            for copies in (False, True):
                if copies:
                    start, end, layer1, layer2 = swap_bits(start), swap_bits(end), layer2, layer1
                questions = 0
                for letter in word:
                    questions = 4 * questions + (swap_bits(letter >> 4) if copies else letter >> 4)
                code = (((1 << 4 | start << 2 | end) << 8 + size | head | questions) << size | layer1) << size | layer2
                if best is None or code < best:
                    best, sign = code, here
                elif code == best and here != sign:
                    sign = 0
    return (best, sign) if sign else (0, 0)


def moment(x, y, a, b):
    """Name and sign of Re <g_x, A(a) B(b) g_y> for shortened words. Zero is (0, 0)."""
    sign = 1
    # A move at question x leaves g_x unchanged. So letters next to g_x or g_y can be dropped.
    if a and a[0] >> 4 == x:
        a = a[1:]
    if b and b[-1] >> 4 == y:
        b = b[:-1]
    if a and a[-1] >> 4 == y:                       # Alice's last letter first passes Bob's word
        sign *= SIGN[a[-1] & 15][total(b)]
        a = a[:-1]
    if b and b[0] >> 4 == x:                        # Bob's first letter first passes Alice's word
        sign *= SIGN[total(a)][b[0] & 15]
        b = b[1:]
    # If one player does nothing, that player's moves at x = y commute with the other word up to a sign.
    if x == y and (not a and total(b) & HELD[ALICE][x] or not b and total(a) & HELD[BOB][x]):
        return 0, 0
    code, s = _name(x, y, a, b)
    return code, sign * s


def pair(left, right):
    """Name and sign of the averaged Re <v, w> for the vectors v and w of two rows."""
    x, a, b = left
    y, c, d = right
    alice, bob = shorten(a[::-1] + c), shorten(b[::-1] + d)
    code, sign = moment(x, y, alice, bob)
    return code, sign * SIGN[total(b)][total(alice)]        # B(b)* passes A(a)* A(c)
