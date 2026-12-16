"""Leaf cells in a region. The same cells as from amr2cell.

The interface follows make_cell in pyramses by Søren Frimann."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product

import numpy as np

from ramzip.core.container import Reader
from ramzip.core.errors import RamzipError
from ramzip.read.names import compressed_file
from ramzip.read.region import THREADS, Region


def read_cells(filename, lo, hi, lmax):
    """Leaf cells, and cells on level lmax, with the centre in the region lo < x < hi (3 numbers each, for a box of
    size 1). Returns a dictionary with the position r, dx, icpu, ilevel, and all hydro variables v"""
    lo, hi = np.asarray(lo, 'f8'), np.asarray(hi, 'f8')
    with ThreadPoolExecutor(THREADS) as pool:
        reader = Reader(filename)
        region = Region(reader, lo, hi, lmax, True, True, pool)
        nvar = int(reader.array('head.hydro', 1, dtype='i4')[4])
        value = region.read(range(nvar))
    x, dx, rank, level = region.cells()
    order = np.lexsort((np.nonzero(region.want)[1], level, rank))       # as amr2cell for each rank
    v = np.stack([value[k] for k in range(nvar)], axis=1).astype('f8')
    return {'r': x[order], 'dx': dx[order], 'icpu': rank[order], 'ilevel': level[order], 'v': v[order]}


def _pieces(lo, hi):
    """Split an interval at the sides of the periodic box. Returns a list of intervals inside it"""
    if hi - lo > 1:
        raise RamzipError('The region is wider than the box')
    shift = np.floor(lo)
    lo, hi = lo - shift, hi - shift
    return [(lo, hi)] if hi <= 1 else [(lo, 1.0), (0.0, hi - 1)]


def cell(source, datadir='.', r=(0.5, 0.5, 0.5), dr=(1.0, 1.0, 1.0), lmax=6, cyclic=True):
    """Leaf cells, and cells on level lmax, with their centre in the region with centre r and size dr.

    source: compressed file, or number of the output in folder datadir. The box has size 1 and is periodic, unless cyclic
    is False. Returns a dictionary: position r (n, 3) inside the box, dx, icpu, ilevel, and the hydro variables
    v (n, nvar)
    """
    filename = compressed_file(source, datadir)
    sides = [(r[d] - dr[d] / 2, r[d] + dr[d] / 2) for d in range(3)]
    regions = product(*[_pieces(*side) for side in sides]) if cyclic else [sides]
    found = [read_cells(filename, *zip(*region), lmax) for region in regions]
    return {name: np.concatenate([f[name] for f in found]) for name in found[0]}
