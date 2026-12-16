"""The global octree, with every oct stored once.

Octs are numbered by level, then by the rank that owns them, then in the order of the rank's own file.
The global number of an oct is its position in this sequence, starting from 0. An oct is identified by its
Morton key on its level; the lowest three bits of the key give the cell in the father oct (x fastest).
Missing octs have number -1. The domain is periodic with one root oct.

Keys are stored as (noct, words) integers. One 64-bit word has room for 3 x 21 bits, which is enough for 22 levels.
Two words, the lowest first, make a 128-bit key for 43 levels. They are used for the same outputs as in RAMSES:
those written with QUADHILBERT.
"""
import numpy as np
from numba import njit

BITS = 21                           # bits per direction in a word
LOW = (1 << BITS) - 1


def max_level(words):
    """An oct on level l has l-1 bits per direction"""
    return words * BITS + 1


@njit(nogil=True, cache=True)
def _spread(x):
    """Insert two zero bits between all bits of a 21-bit integer"""
    x = (x | x << 32) & 0x1f00000000ffff
    x = (x | x << 16) & 0x1f0000ff0000ff
    x = (x | x << 8) & 0x100f00f00f00f00f
    x = (x | x << 4) & 0x10c30c30c30c30c3
    return (x | x << 2) & 0x1249249249249249


@njit(nogil=True, cache=True)
def _compact(x):
    """Inverse of _spread"""
    x = x & 0x1249249249249249
    x = (x | x >> 2) & 0x10c30c30c30c30c3
    x = (x | x >> 4) & 0x100f00f00f00f00f
    x = (x | x >> 8) & 0x1f0000ff0000ff
    x = (x | x >> 16) & 0x1f00000000ffff
    return (x | x >> 32) & 0x1fffff


@njit(nogil=True, cache=True)
def set_key(key, i, ix, iy, iz):
    """Morton key of oct i from its integer coordinates"""
    for w in range(key.shape[1]):
        s = BITS * w
        key[i, w] = _spread(ix >> s & LOW) | _spread(iy >> s & LOW) << 1 | _spread(iz >> s & LOW) << 2


@njit(nogil=True, cache=True)
def coordinate(key, i, dim):
    """Inverse of set_key, for one direction"""
    x = np.int64(0)
    for w in range(key.shape[1]):
        x |= _compact(key[i, w] >> dim) << (BITS * w)
    return x


@njit(nogil=True, cache=True)
def father_keys(key):
    """Shift the keys three bits to the right"""
    out = np.empty_like(key)
    for i in range(key.shape[0]):
        for w in range(key.shape[1]):
            out[i, w] = key[i, w] >> 3
            if w + 1 < key.shape[1]:
                out[i, w] |= (key[i, w + 1] & 7) << (3 * BITS - 3)
    return out


@njit(nogil=True, cache=True)
def _compare(a, i, b, j):
    """-1, 0, 1 if key a[i] is smaller than, equal to, or larger than b[j]"""
    for w in range(a.shape[1] - 1, -1, -1):
        if a[i, w] != b[j, w]:
            return -1 if a[i, w] < b[j, w] else 1
    return 0


@njit(nogil=True, cache=True)
def find(keys, order, wanted):
    """Position of each wanted key in keys, or -1. order sorts keys"""
    out = np.empty(wanted.shape[0], np.int64)
    for i in range(wanted.shape[0]):
        lo, hi = 0, order.size
        while lo < hi:
            mid = (lo + hi) >> 1
            if _compare(keys, order[mid], wanted, i) < 0:
                lo = mid + 1
            else:
                hi = mid
        out[i] = order[lo] if lo < order.size and _compare(keys, order[lo], wanted, i) == 0 else -1
    return out


@njit(nogil=True, cache=True)
def _link_sons(father, key, son, i0, i1):
    for i in range(i0, i1):
        son[father[i], key[i, 0] & 7] = i


@njit(nogil=True, cache=True)
def _link_neighbours(father, key, son, nbor, i0, i1):
    for i in range(i0, i1):
        f, cell = father[i], key[i, 0] & 7
        for d in range(6):                              # -x, +x, -y, +y, -z, +z
            bit = 1 << (d >> 1)
            inside = ((cell & bit) != 0) != (d & 1)     # the neighbour has the same father
            g = f if inside else nbor[f, d]
            nbor[i, d] = son[g, cell ^ bit] if g >= 0 else -1


class Tree:
    """
    start[l, r]  first oct of rank r+1 on level l+1; that rank owns start[l, r] .. start[l, r+1]-1
    key          (noct, words) Morton key of each oct on its level
    father       oct containing the father cell; the cell is key[:, 0] & 7
    son          (noct, 8) octs refining each cell
    nbor         (noct, 6) neighbouring octs on the same level in directions -x, +x, -y, +y, -z, +z
    """

    def __init__(self, counts, owned_keys, pool):
        """counts[l, r] is the number of octs; owned_keys[r] the keys of rank r+1, ordered by level"""
        self.nlevel, self.ncpu = counts.shape
        ends = np.cumsum(counts, dtype='i8').reshape(counts.shape)
        self.start = np.zeros((self.nlevel, self.ncpu + 1), 'i8')
        self.start[:, 1:] = ends
        self.start[1:, 0] = ends[:-1, -1]
        self.noct = n = int(ends[-1, -1])
        if n >= 2**31:
            raise NotImplementedError('More than 2^31 octs')
        words = owned_keys[0].shape[1]
        if self.nlevel > max_level(words):
            raise NotImplementedError(f'More than {max_level(words)} levels')

        self.key = np.empty((n, words), 'i8')
        for r in range(self.ncpu):
            pos = 0
            for l in range(self.nlevel):
                i0, i1 = self.owned(l, r)
                self.key[i0:i1] = owned_keys[r][pos:pos + i1 - i0]
                pos += i1 - i0

        if self.level(0) != (0, 1):
            raise ValueError('Expected exactly one root oct')
        self.order = list(pool.map(lambda l: np.lexsort(self.key[slice(*self.level(l))].T), range(self.nlevel)))
        self.father = np.full(n, -1, 'i4')
        self.son = np.full((n, 8), -1, 'i4')
        self.nbor = np.full((n, 6), -1, 'i4')
        self.nbor[0] = 0                                # periodic: the root oct is its own neighbour
        for l in range(1, self.nlevel):
            ranks = [self.owned(l, r) for r in range(self.ncpu)]

            def find_father(octs):
                i0, i1 = octs
                self.father[i0:i1] = self.lookup(l - 1, father_keys(self.key[i0:i1]))
                if (self.father[i0:i1] < 0).any():
                    raise ValueError(f'Octs without a father on level {l + 1}')
            list(pool.map(find_father, ranks))
            list(pool.map(lambda x: _link_sons(self.father, self.key, self.son, *x), ranks))
            list(pool.map(lambda x: _link_neighbours(self.father, self.key, self.son, self.nbor, *x), ranks))

    def owned(self, l, r):
        """First oct of rank r+1 on level l+1, and last oct + 1"""
        return int(self.start[l, r]), int(self.start[l, r + 1])

    def level(self, l):
        """The same for all octs on level l+1"""
        return int(self.start[l, 0]), int(self.start[l, -1])

    def lookup(self, l, keys):
        """Global numbers of the octs with the given keys on level l+1"""
        i0, i1 = self.level(l)
        out = find(self.key[i0:i1], self.order[l], keys)
        out[out >= 0] += i0
        return out
