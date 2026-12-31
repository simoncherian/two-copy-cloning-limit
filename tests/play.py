"""Plays the real game with matrices. It knows nothing about the word rules or the certificate, so it can test both."""
import numpy as np

PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1.])]
BELL = np.eye(2) / 2 ** .5


def two_copy_pauli(mask):
    return np.kron(PAULI[mask >> 2], PAULI[mask & 3])


def project(state, x, a, b):
    """The referee's test at question x: both tested pairs must be in the Bell state. a, b are the private dimensions."""
    t = state.reshape(2, 2, 2, 2, a, 2, 2, b)                   # R1 R2, A1 A2 private, B1 B2 private
    for copy in (0, 1):
        tested = 2 + copy if x >> (1 - copy) & 1 == 0 else 5 + copy
        overlap = np.tensordot(BELL, t, axes=([0, 1], [copy, tested]))
        t = np.moveaxis(np.multiply.outer(BELL, overlap), [0, 1], [copy, tested])
    return t.reshape(4, 4 * a, 4 * b)


def pulled_back(alice, bob, state, x):
    """Respond, test, and undo the responses."""
    a, b = len(alice[0]) // 4, len(bob[0]) // 4
    after = project(np.einsum('ij,kl,rjl->rik', alice[x], bob[x], state, optimize=True), x, a, b)
    return np.einsum('ji,lk,rjl->rik', alice[x].conj(), bob[x].conj(), after, optimize=True)


class Strategy:
    """Four unitaries for each player and a state of shape (4, 4a, 4b): referee, Alice, Bob."""

    def __init__(self, alice, bob, state):
        accepted = [pulled_back(alice, bob, state, x) for x in range(4)]
        passed = [np.vdot(v, v).real for v in accepted]
        self.score = sum(passed) / 4
        self.share = [p / sum(passed) for p in passed]
        self.g = [v / sum(passed) ** .5 for v in accepted]
        self.a, self.b = len(alice[0]) // 4, len(bob[0]) // 4
        self.alice, self.bob, self.known = alice, bob, {}

    def move(self, unitaries, letter, private):
        u = unitaries[letter >> 4]
        return u.conj().T @ np.kron(two_copy_pauli(letter & 15), np.eye(private)) @ u

    def vector(self, row):
        """A(a) B(b) g_x. Each letter acts on the player and, complex conjugated, on the referee."""
        x, a, b = row
        if row not in self.known:
            if a:
                v = np.einsum('ij,rjk->rik', self.move(self.alice, a[0], self.a), self.vector((x, a[1:], b)))
                v = np.tensordot(two_copy_pauli(a[0] & 15).conj(), v, axes=(1, 0))
            elif b:
                v = np.einsum('ij,rkj->rki', self.move(self.bob, b[0], self.b), self.vector((x, a, b[1:])))
                v = np.tensordot(two_copy_pauli(b[0] & 15).conj(), v, axes=(1, 0))
            else:
                v = self.g[x]
            self.known[row] = v
        return self.known[row]

    def real_vectors(self, rows):
        """One real row per vector, so that dot products give Re <v, w>."""
        v = np.array([self.vector(row).ravel() for row in rows])
        return np.concatenate([v.real, v.imag], 1)


def random_unitaries(rng, n):
    return [np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0] for _ in range(4)]


def random_strategy(rng, a, b):
    state = rng.normal(size=(4, 4 * a, 4 * b)) + 1j * rng.normal(size=(4, 4 * a, 4 * b))
    return Strategy(random_unitaries(rng, 4 * a), random_unitaries(rng, 4 * b), state / np.linalg.norm(state))


def best_known_strategy(file, rng):
    """The strategy with score 0.574815156. The state is found by repeating the averaged test."""
    data, same = np.load(file), np.eye(8)
    alice, bob = [same, data['A01'], data['A10'], same], [same, data['B01'], data['B10'], same]
    state = rng.normal(size=(4, 8, 8)) + 0j
    for _ in range(400):
        state = sum(pulled_back(alice, bob, state, x) for x in range(4))
        state = state / np.linalg.norm(state)
    return Strategy(alice, bob, state)
