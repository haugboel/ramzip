"""Particles stored relative to the octree (option particles = cell).

The particles of a rank are sorted by leaf cell, and by id inside a cell. Only the number of particles in each leaf
cell is stored, so the cell, level and rank of a particle follow from the octree. The position inside the cell is
stored in three unsigned integers with offset_bits = b bits:

  position = (cell + (offset + 1/2) / 2^b) * cell size

This puts the particle in the middle of its interval. The error is at most 2^-(b+1) of the cell, and a particle never
leaves its cell, or the half of the cell it is in, which decides between which cells RAMSES interpolates.

For tracer particles the velocity and hydro variables are not stored, but interpolated from the grid like RAMSES
does. Other particles, e.g. dark matter, have no tracer variables, and their velocity is stored in single precision.
The mass is stored in single precision. The order of the particles in the original file is lost.
"""
import numpy as np
from numba import njit

from ramzip.core import codec
from ramzip.core.errors import RamzipError
from ramzip.core.layout import ID, LEVEL, MASS, VELOCITY
from ramzip.core.predict import find_leaf
from ramzip.core.tree import coordinate


@njit(nogil=True, cache=True)
def _locate(son, nlevel, boxlen, position, bits, first, leaf, offset):
    """For each particle the leaf cell and the offsets in it. leaf = 8 * oct + cell, or -1 if the particle is not in
    an oct owned by the rank. first[l], first[l + 1]: range of octs of the rank on level l+1, see Tree.owned"""
    x = np.empty(3)
    for i in range(leaf.size):
        for d in range(3):
            x[d] = position[d, i] / boxlen
        leaf[i] = -1
        if not (x.min() >= 0.0 and x.max() < 1.0):
            continue
        g, l, c = find_leaf(son, nlevel, x)
        if not first[l, 0] <= g < first[l, 1]:
            continue
        leaf[i] = 8 * g + c
        for d in range(3):
            y = x[d] * 2.0**(l + 1)
            offset[d, i] = np.int64((y - np.floor(y)) * 2.0**bits)


@njit(nogil=True, cache=True)
def _count(leaf, first, son, count):
    """Number of particles in each leaf cell of a rank. Cells are numbered by oct, and then 0-7. leaf is sorted"""
    i = n = 0
    for l in range(first.shape[0]):
        for g in range(first[l, 0], first[l, 1]):
            for c in range(8):
                if son[g, c] < 0:
                    count[n] = 0
                    while i < leaf.size and leaf[i] == 8 * g + c:
                        count[n] += 1
                        i += 1
                    n += 1


@njit(nogil=True, cache=True)
def _positions(key, son, first, count, offset, bits, boxlen, position, size):
    """Inverse of _locate and _count. size is the size of the cell of each particle"""
    i = n = 0
    for l in range(first.shape[0]):
        dx = 0.5**(l + 1)
        for g in range(first[l, 0], first[l, 1]):
            for c in range(8):
                if son[g, c] >= 0:
                    continue
                for _ in range(count[n]):
                    for d in range(3):
                        cell = 2 * coordinate(key, g, d) + (c >> d & 1)
                        position[d, i] = (cell + (offset[d, i] + 0.5) / 2.0**bits) * dx * boxlen
                    size[i] = dx * boxlen
                    i += 1
                n += 1


def _owned(tree, r):
    return np.array([tree.owned(l, r) for l in range(tree.nlevel)], 'i8')


def _offset_type(bits):
    return 'u2' if bits == 16 else 'u4'


def check(tails):
    """Files with star or sink records after the known ones can not be stored in this way"""
    if any(t.size for t in tails):
        raise RamzipError('particles = cell is not possible with star or sink particles. Use particles = native')


def encode(tree, r, boxlen, npart, record, bits, zlevel, velocity):
    """record(k) returns record k of the particle file. velocity: store it, since there are no tracer variables.
    Returns (list of (name, level, data), order of the particles)"""
    first = _owned(tree, r)
    leaf, offset = np.empty(npart, 'i8'), np.empty((3, npart), _offset_type(bits))
    position = np.stack([record(k).astype('f8') for k in range(3)])
    _locate(tree.son, tree.nlevel, boxlen, position, bits, first, leaf, offset)
    if (leaf < 0).any():
        raise RamzipError(f'Rank {r + 1} has {np.count_nonzero(leaf < 0)} particles outside of its own cells. '
                          f'Use particles = native or single')
    order = np.lexsort((record(ID)[:npart], leaf))
    count = np.empty(sum(np.count_nonzero(tree.son[i0:i1] < 0) for i0, i1 in first), 'i4')
    _count(leaf[order], first, tree.son, count)
    assert count.sum() == npart

    blocks = [('part.count', 0, count)]
    blocks += [('part.offset', d, offset[d, order]) for d in range(3)]
    blocks += [('part', k, record(k)[order]) for k in (ID, LEVEL)]
    stored = [MASS] + ([VELOCITY, VELOCITY + 1, VELOCITY + 2] if velocity else [])
    blocks += [('part', k, record(k)[order].astype('f4')) for k in stored]
    return [(name, level, codec.pack(x, zlevel)) for name, level, x in blocks], order


def decode_positions(reader, tree, r, boxlen, npart, bits):
    """Returns position (3, npart) and the size of the cell of each particle"""
    count = reader.array('part.count', r + 1, dtype='i4')
    offset = np.stack([reader.array('part.offset', r + 1, d, _offset_type(bits)) for d in range(3)])
    assert count.sum() == npart == offset.shape[1]
    position, size = np.empty((3, npart)), np.empty(npart)
    _positions(tree.key, tree.son, _owned(tree, r), count, offset, bits, boxlen, position, size)
    return position, size
