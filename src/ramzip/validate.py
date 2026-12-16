"""Compare the files of a restored output with the original, and measure the differences.

Independent of how the output was compressed: it only reads the two sets of files. compress.py uses it, unless
validate is off. Files that are not bitwise identical are compared number by number, and particles by id.
"""
import filecmp
import os
from collections import namedtuple

import numpy as np
from numba import njit

from ramzip.core.layout import (FIRST_TRACER, ID, LEVEL, MASS, VELOCITY, AmrHeader, ParticleLayout, header,
                                open_words, real_type, reference, scan_directory)

HYDRO = ['density', 'velocity x', 'velocity y', 'velocity z', 'B left x', 'B left y', 'B left z',
         'B right x', 'B right y', 'B right z', 'pressure']
GRAVITY = ['acceleration x', 'acceleration y', 'acceleration z', 'potential']
PARTICLES = ['velocity x', 'velocity y', 'velocity z', 'mass']
TRACER = ['density', 'momentum x', 'momentum y', 'momentum z', 'energy', 'B x', 'B y', 'B z']
ROUNDOFF = 2.0**-24                     # largest relative error when rounding to single precision
TINY = 2.0**-150                        # largest error for numbers below the normal range of single precision

# what: kind and variable. n: how many numbers, different: how many of these are different,
# largest: largest difference relative to the number itself, rms: rms difference / rms value
Row = namedtuple('Row', 'what n different largest rms')
# What is counted for each variable in a file: the columns of 'sums' below. DIFF2, SUM2: sums of squares
N, DIFFERENT, LARGEST, DIFF2, SUM2 = range(5)


@njit(nogil=True, cache=True)
def _reals(w, pos, size):
    """The reals in the record at w[pos], in double precision"""
    x = w[pos + 1:pos + 1 + w[pos] // 4].copy()
    return x.view(np.float64) if size == 2 else x.view(np.float32).astype(np.float64)


@njit(nogil=True, cache=True)
def _add(x, y, sums, absolute=False):
    """Add the differences between original x and restored y. absolute: LARGEST is not relative"""
    sums[N] += x.size
    for i in range(x.size):
        diff = abs(x[i] - y[i])
        sums[SUM2] += x[i]**2
        if diff == 0.0:
            continue
        sums[DIFFERENT] += 1
        sums[DIFF2] += diff**2
        if not absolute:
            if diff <= TINY:
                continue                        # the relative difference can be large, but is only rounding
            diff = diff / abs(x[i]) if x[i] != 0.0 else np.inf
        sums[LARGEST] = max(sums[LARGEST], diff)


@njit(nogil=True, cache=True)
def _compare_blocks(a, pa, size_a, b, pb, size_b, nvar, sums):
    """Walk through the blocks of two hydro or grav files. Returns False if they have different blocks"""
    while pa < a.size and pb < b.size:
        n = a[pa + 4]
        if a[pa + 1] != b[pb + 1] or n != b[pb + 4]:                            # level, number of octs
            return False
        pa, pb = pa + 6, pb + 6
        if n == 0:
            continue
        for _ in range(8):
            for ivar in range(nvar):
                if a[pa] != 4 * size_a * n or b[pb] != 4 * size_b * n:
                    return False
                _add(_reals(a, pa, size_a), _reals(b, pb, size_b), sums[ivar])
                pa, pb = pa + size_a * n + 2, pb + size_b * n + 2
    return pa == a.size and pb == b.size


# The next functions compare two files. type_a, type_b: type of the reals in them. They return if the files agree in
# everything that must be identical, and sums (variable, column)

def _compare_amr(kind, a, b, type_a, type_b):
    """Only the reals may differ, by rounding"""
    good = np.array_equal(a, b) or (type_a != type_b and np.array_equal(reference(a, kind, type_a, type_b), b))
    return good, np.zeros((0, 5))


def _compare_cells(kind, a, b, type_a, type_b):
    """hydro and grav files"""
    (head, pa), (found, pb) = header(a, kind, type_a, type_b), header(b, kind, type_b, type_b)
    nvar = int(head[4])
    sums = np.zeros((nvar, 5))
    size_a, size_b = (np.dtype(t).itemsize // 4 for t in (type_a, type_b))
    return np.array_equal(head, found) and _compare_blocks(a, pa, size_a, b, pb, size_b, nvar, sums), sums


def _compare_particles(kind, a, b, type_a, type_b):
    """The particles can have another order"""
    p, q = ParticleLayout(a, type_a), ParticleLayout(b, type_b)
    sums = np.zeros((p.nrecord, 5))
    if (p.npart, p.nrecord) != (q.npart, q.nrecord):
        return False, sums

    def record(words, layout, k):
        start = layout.position[k] + 1
        return words[start:start + layout.length(k)].copy().view(layout.dtype(k))[:p.npart]
    id_a, id_b = record(a, p, ID), record(b, q, ID)
    order_a = order_b = slice(None)
    if not np.array_equal(id_a, id_b):
        order_a, order_b = np.argsort(id_a, kind='stable'), np.argsort(id_b, kind='stable')
    for k in range(p.nrecord):
        _add(record(a, p, k)[order_a].astype('f8'), record(b, q, k)[order_b].astype('f8'), sums[k], k < VELOCITY)
    return not sums[[ID, LEVEL], DIFFERENT].any(), sums


# function, and the message if it does not return True
COMPARE = {'amr': (_compare_amr, ' differs'),
           'hydro': (_compare_cells, ' has another structure'),
           'grav': (_compare_cells, ' has another structure'),
           'part': (_compare_particles, ': not the same particles')}


def _rows(kind, names, sums):
    """sums: (file, variable, column). Variables without a name get a number"""
    total, largest = sums.sum(axis=0), sums[:, :, LARGEST].max(axis=0)
    names = names + [f'variable {k + 1}' for k in range(len(names), len(total))]
    return [Row(f'{kind} {name}', int(x[N]), int(x[DIFFERENT]), top, (x[DIFF2] / x[SUM2])**0.5 if x[SUM2] > 0 else 0.0)
            for name, x, top in zip(names, total, largest)]


def _particle_rows(sums, boxlen):
    """The three directions of the position are one row, with differences relative to the box"""
    position = sums[:, :VELOCITY]
    n, different, diff2 = (position[:, :, k].sum() for k in (N, DIFFERENT, DIFF2))
    return [Row('part position (difference / box size)', int(n), int(different),
                position[:, :, LARGEST].max() / boxlen, (diff2 / max(n, 1))**0.5 / boxlen)] + \
        _rows('part', PARTICLES, sums[:, VELOCITY:MASS + 1]) + _rows('part tracer', TRACER, sums[:, FIRST_TRACER:])


def compare(original, restored, pool):
    """Returns (list of rows, list of errors, number of files, number of identical files).
    Errors are differences that no option allows"""
    ncpu, stems, other = scan_directory(original)
    names = {kind: [f'{stem}{r + 1:05d}' for r in range(ncpu)] for kind, stem in stems.items()}
    expected = sum(names.values(), other)
    if sorted(os.listdir(restored)) != sorted(expected):
        return [], ['the outputs do not have the same files'], len(expected), 0
    _, errors, _ = filecmp.cmpfiles(original, restored, other, shallow=False)
    errors = [f'{name} differs' for name in errors]
    same, rows, types = len(other) - len(errors), [], {}

    for kind in [kind for kind in COMPARE if kind in stems]:
        pairs = [[open_words(os.path.join(path, name)) for path in (original, restored)] for name in names[kind]]
        if kind in ('amr', 'part'):                         # hydro and grav files have the type of the amr files
            types[kind] = [real_type(words, kind) for words in pairs[0]]
        function, message = COMPARE[kind]
        found = list(pool.map(lambda pair: function(kind, *pair, *types.get(kind, types['amr'])), pairs))
        same += sum(pool.map(lambda pair: np.array_equal(*pair), pairs))
        errors += [name + message for name, (good, _) in zip(names[kind], found) if not good]
        sums = np.stack([s for _, s in found])
        if kind == 'amr':
            boxlen = AmrHeader.from_file(pairs[0][0]).boxlen
        elif kind == 'part':
            rows += _particle_rows(sums, boxlen)
        else:
            rows += _rows(kind, HYDRO if kind == 'hydro' else GRAVITY, sums)
    return rows, errors, len(expected), same


def check(rows, options):
    """Returns the variables that differ more than the options allow"""
    bad = []
    for row in rows:
        kind, name = row.what.split(' ', 1)
        if kind == 'part':
            exact = options['particles'] == 'native' and options['particle_files'] != 'single'
            derived = options['particles'] == 'cell' and name != 'mass'
        else:
            exact = options['grid'] == 'native'
            derived = options['gravity'] == 'potential' and row.what.startswith('grav acceleration')
        good = derived or (row.different == 0 if exact else row.largest <= ROUNDOFF * (1 + 1e-6))
        if not good:
            bad.append(f'{row.what}: largest difference {row.largest:.1e}')
    return bad


def table(rows):
    """Lines for the log file"""
    lines = ['                                              not identical   largest rel.   rms difference',
             'variable                                       of all [%]      difference     / rms value']
    lines += [f'{r.what:42s}{100 * r.different / max(r.n, 1):14.3f}{r.largest:17.2e}{r.rms:15.2e}'
              for r in rows if r.different]
    same = [r.what for r in rows if not r.different]
    return (lines if len(same) < len(rows) else []) + ([f'identical: {", ".join(same)}'] if same else [])
