"""A region on a uniform grid. The same as from amr2cube, but periodic.

The interface follows make_cube in pyramses by Søren Frimann."""
import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from ramzip.core.container import Reader
from ramzip.read.names import compressed_file
from ramzip.read.region import THREADS, Region
from ramzip.read.variables import cell_value, needed_variables


@njit(nogil=True, cache=True)
def _fill(cube, first, lmax, x, dx, value):
    """Copy the cells to the part of the cube that they overlap with. first: position of the cube in the box"""
    for i in range(value.size):
        n = 2**lmax
        a, b = np.empty(3, np.int64), np.empty(3, np.int64)
        for d in range(3):
            a[d] = max(np.int64((x[i, d] - 0.5 * dx[i]) * n) - first[d], 0)
            b[d] = max(min(np.int64((x[i, d] + 0.5 * dx[i]) * n) - first[d], cube.shape[2 - d]), 0)
        cube[a[2]:b[2], a[1]:b[1], a[0]:b[0]] = value[i]


def read_cube(filename, lo, hi, lmax, type=1, cyclic=True):
    """See cube, but for the region lo < x < hi. It can extend outside of the box: then the offset has cells below 1 or
    above 2^lmax, and these have the values of their periodic image, or 0 if cyclic is False"""
    n = 2**lmax
    hi = np.maximum(hi, np.asarray(lo) + 1.5 / n)                       # as amr2cube
    first, last = np.trunc(np.asarray(lo) * n).astype('i8'), np.trunc(hi * n).astype('i8')
    cube = np.zeros(np.maximum(last - first, 0)[::-1], 'f4')
    offset = [int(k) for d in range(3) for k in (first[d] + 1, last[d])]
    kind, variables = needed_variables(type)
    with ThreadPoolExecutor(THREADS) as pool:
        reader = Reader(filename)
        right_field = kind == 'hydro' and any(7 <= k <= 9 for k in variables)
        region = Region(reader, first / n, last / n, lmax, False, right_field, pool)
        value = region.read(variables, kind) if variables else {}
    x, dx, rank, level = region.cells()
    value = cell_value(type, {k: v.astype('f8') for k, v in value.items()}, dx, rank, level, reader)
    images = [range(first[d] // n, (last[d] - 1) // n + 1) if cyclic else [0] for d in range(3)]    # 0: the box itself
    for shift in itertools.product(*images):
        _fill(cube, first - np.array(shift) * n, lmax, x, dx, np.asarray(value, 'f8'))
    return cube, offset


def cube(source, datadir='.', r=(0.5, 0.5, 0.5), dr=(1.0, 1.0, 1.0), lmax=6, type=1, cyclic=True):
    """Uniform grid of level lmax for the region with centre r and size dr. See docs/howto.md for the types.

    source: compressed file, or number of the output in folder datadir. The box has size 1 and is periodic. With cyclic =
    False the cube is 0 outside of it. Returns the cube (nz, ny, nx) in single precision, and the offset: first and last
    cell in x, y and z, counted from 1"""
    lo, hi = [r[d] - dr[d] / 2 for d in range(3)], [r[d] + dr[d] / 2 for d in range(3)]
    return read_cube(compressed_file(source, datadir), lo, hi, lmax, type, cyclic)
