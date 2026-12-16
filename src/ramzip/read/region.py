"""Find and decode only the parts of a compressed file that are needed for a region.

Only blocks (the data of one rank, level and variable) with cells in the region are read. Some values in the file are
relative to a prediction from other cells, see model.hydro_steps, and then these cells are needed too:
  - The right magnetic field comes from the left field of the cell next to it
  - Refined cells, which are wanted if lmax is smaller than the finest level, come from the sons, down to the leaf cells
So class Region first finds all octs that are needed. They make a small octree of their own, on which the functions
in predict.py work in the same way as on the complete octree.
"""
import os

import numpy as np
from numba import njit

from ramzip.core import codec
from ramzip.core.model import KEYS, Fields, block_name, gravity_steps, hydro_steps
from ramzip.core.restore import read_amr_header
from ramzip.core.tree import coordinate, father_keys, find, set_key

THREADS = min(16, os.cpu_count() or 1)


@njit(nogil=True, cache=True)
def _near(key, l, lo, hi, margin):
    """Which octs on level l+1 overlap with the region plus a margin, in units of the oct? The box is periodic"""
    size = 0.5**l
    near = np.empty(key.shape[0], np.bool_)
    for i in range(key.shape[0]):
        near[i] = True
        for d in range(3):
            x = coordinate(key, i, d) * size
            found = False
            for shift in range(int(np.floor(lo[d])) - 1, int(np.ceil(hi[d])) + 1):
                found |= x + shift + size * (1 + margin) >= lo[d] and x + shift - size * margin <= hi[d]
            near[i] &= found
    return near


@njit(nogil=True, cache=True)
def _wanted(key, l, lo, hi, by_centre, refined, at_lmax):
    """Cells that belong to the result: in the region, and not refined or on level lmax. A cell is in the region if
    the centre is (by_centre), or if any part of it or of its periodic images is"""
    dx = 0.5**(l + 1)
    want = np.empty((key.shape[0], 8), np.bool_)
    for i in range(key.shape[0]):
        for c in range(8):
            ok = at_lmax or not refined[i] >> c & 1
            for d in range(3):
                x = (2 * coordinate(key, i, d) + (c >> d & 1)) * dx
                if by_centre:
                    ok = ok and lo[d] < x + 0.5 * dx < hi[d]
                else:
                    inside = False
                    for shift in range(int(np.floor(lo[d])), int(np.ceil(hi[d]))):
                        inside |= x + shift + dx > lo[d] and x + shift < hi[d]
                    ok = ok and inside
            want[i, c] = ok
    return want


@njit(nogil=True, cache=True)
def _neighbour_keys(key, l, d):
    """Keys of the octs at the right side in direction d"""
    out, x = np.empty_like(key), np.empty(3, np.int64)
    for i in range(key.shape[0]):
        for k in range(3):
            x[k] = coordinate(key, i, k)
        x[d] = (x[d] + 1) & ((np.int64(1) << l) - 1)
        set_key(out, i, x[0], x[1], x[2])
    return out


@njit(nogil=True, cache=True)
def _centres(key, octs, c, dx):
    x = np.empty((octs.size, 3))
    for i in range(octs.size):
        for d in range(3):
            x[i, d] = (2 * coordinate(key, octs[i], d) + (c[i] >> d & 1) + 0.5) * dx[i]
    return x


class Region:
    """The octs needed for a region, numbered by level, then rank, then their order in the file.

    start, key, son, nbor   as in tree.Tree, but with -1 for sons and neighbours that are not needed
    want                    (noct, 8) which cells belong to the result
    piece                   list of (level, rank, number in the block of the rank, first oct, last oct + 1)
    refined, border[r, l]   blocks of the compressed file, see model.py"""

    def __init__(self, reader, lo, hi, lmax, by_centre, right_field, pool):
        """Cells in lo < x < hi on levels up to lmax. by_centre: see _wanted. right_field: if one of the variables is the
        right magnetic field, so the octs at the right side are needed"""
        self.reader, self.pool = reader, pool
        self.lo, self.hi, self.lmax, self.right_field = lo, hi, lmax, right_field
        head = read_amr_header(reader)
        self.nlevel, self.boxlen = head.nlevel, head.boxlen
        self.start, self.piece, self.refined, self.border = [0], [], {}, {}
        keys, sons, nbors, wants = [], [], [], []

        none = np.empty((0, head.key_words), 'i8')
        fathers = none                                  # keys on the previous level, if sons of these octs are needed
        for l in range(self.nlevel):
            number, key, father, refined, rank = self._find_candidates(l, fathers, none)
            want = np.zeros((len(key), 8), '?')
            if l + 1 <= lmax:
                want = _wanted(key, l, lo, hi, by_centre, refined, l + 1 == lmax)
            need = want.any(axis=1) | (father >= 0)
            nbor = np.full((len(key), 6), -1, 'i8')     # only the right sides are used
            if right_field:
                order = np.lexsort(key.T)
                for d in range(3):
                    nbor[:, 2 * d + 1] = find(key, order, _neighbour_keys(key, l, d))
                beside = nbor[want.any(axis=1)]
                need[beside[beside >= 0]] = True

            first = self.start[-1]
            new = np.where(need, first + np.cumsum(need) - 1, -1)                   # number of each oct in the Region
            nbor = np.where(nbor >= 0, new[nbor], -1)
            number, key, father, rank, want, nbor = (x[need] for x in (number, key, father, rank, want, nbor))
            if l > 0:
                inside = father >= 0
                sons[-1][father[inside], key[inside, 0] & 7] = first + np.flatnonzero(inside)
            for r in np.unique(rank):
                i0, i1 = np.searchsorted(rank, (r, r + 1))
                self.piece.append((l, int(r), number[i0:i1], first + i0, first + i1))
            keys.append(key)
            nbors.append(nbor)
            wants.append(want)
            sons.append(np.full((len(key), 8), -1, 'i4'))
            self.start.append(first + len(key))
            fathers = key if right_field or l + 1 >= lmax else none

        self.key, self.son, self.nbor, self.want = (np.concatenate(x) for x in (keys, sons, nbors, wants))
        self.noct = self.start[-1]

    def _find_candidates(self, l, fathers, none):
        """All octs on level l+1 that may be needed, sorted by rank. Returns for each oct the number in the block of the
        rank, key, position of the father in 'fathers' or -1, refined cells, and rank"""
        names = KEYS[:none.shape[1]]
        order = np.lexsort(fathers.T)
        nothing = np.empty(0, 'i8'), none, np.empty(0, 'i8'), np.empty(0, 'u1')

        def read_rank(r):
            if l + 1 > self.lmax and not len(fathers) or not self.reader.has('key', r + 1, l + 1):
                return nothing
            key = np.stack([np.cumsum(self.reader.array(name, r + 1, l + 1, 'i8')) for name in names], axis=1)
            father = find(fathers, order, father_keys(key))
            use = father >= 0
            if l + 1 <= self.lmax:
                use |= _near(key, l, self.lo, self.hi, 1 if self.right_field else 0)
            if not use.any():
                return nothing
            refined = self.refined[r, l] = self.reader.array('refined', r + 1, l + 1)
            self.border[r, l] = self.reader.array('border', r + 1, l + 1)
            return np.flatnonzero(use), key[use], father[use], refined[use]
        found = list(self.pool.map(read_rank, range(self.reader.meta['ncpu'])))
        rank = np.repeat(np.arange(len(found)), [len(x[0]) for x in found])
        return [np.concatenate(x) for x in zip(*found)] + [rank]

    def read(self, variables, kind='hydro'):
        """Returns {number of the variable: value of the wanted cells}. Variables are counted from 0"""
        meta = self.reader.meta
        nvar = int(self.reader.array(f'head.{kind}', 1, dtype='i4')[4])
        fields = Fields(self, meta['dtype'][kind], meta['pressure_factor'])
        if kind == 'grav':
            fields.start_gravity()
            steps = gravity_steps(nvar)[:1]
        else:
            steps = hydro_steps(nvar)
        needed = set(variables)                         # and those that their predictions use
        for step in steps:
            if step.ivar in variables:
                if step.rule in ('velocity', 'pressure'):
                    needed.add(0)
                elif step.rule == 'right':
                    needed.add(step.ivar - 3)
        out = {}
        for step in steps:
            if step.ivar in needed:
                for l in reversed(range(self.nlevel)):
                    self._read_level(fields, step, l)
            if step.ivar in variables:
                out[step.ivar] = fields.slot[step.slot][self.want]
        return out

    def _read_level(self, fields, step, l):
        def read_piece(piece):
            _, r, number, i0, i1 = piece
            buffers = self.reader.get(block_name(step), r + 1, l + 1)
            # which cells of all octs in the block are predicted, as bits. The same as the mask in Fields.predict
            mask = self.refined[r, l]
            if step.rule == 'pressure':
                mask = np.full(len(mask), 255, 'u1')
            elif step.rule == 'right':                  # the cells at the right side only if there is a neighbour
                left_side = sum(1 << c for c in range(8) if not c >> step.dim & 1)
                mask = np.where(self.border[r, l] >> step.dim & 1, 255, left_side).astype('u1')
            pred, _ = fields.predict(step, l, i0, i1)
            fields.slot[step.slot][i0:i1] = codec.decode_part(buffers, fields.dtype, mask, number, pred)
        list(self.pool.map(read_piece, [p for p in self.piece if p[0] == l]))

    def cells(self):
        """Returns centre (n, 3), size, rank and level of the wanted cells, in the order of 'want'"""
        octs, c = np.nonzero(self.want)
        level = np.searchsorted(self.start, octs, side='right')
        rank = np.empty(self.noct, 'i4')
        for _, r, _, i0, i1 in self.piece:
            rank[i0:i1] = r + 1
        dx = 0.5**level
        return _centres(self.key, octs, c, dx), dx, rank[octs], level.astype('i4')
