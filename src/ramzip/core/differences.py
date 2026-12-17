"""Differences between the restored values and the original, for the table in ramzip.log.

OutputChecker in output_io.py adds up the columns below for each variable, while it compares the restored output
with the original. The original is not rounded here: the table shows what is lost by single precision, and how far
derived values are from the original.
"""
from collections import namedtuple

import numpy as np
from numba import njit

from ramzip.core.layout import FIRST_TRACER, MASS, VELOCITY
from ramzip.core.model import MHD

# Names of the variables in MHD outputs. Pure hydro has the same without B
HYDRO = ['density', 'velocity x', 'velocity y', 'velocity z', 'B left x', 'B left y', 'B left z',
         'B right x', 'B right y', 'B right z', 'pressure']
GRAVITY = ['acceleration x', 'acceleration y', 'acceleration z', 'potential']
PARTICLES = ['velocity x', 'velocity y', 'velocity z', 'mass']
TRACER = ['density', 'momentum x', 'momentum y', 'momentum z', 'energy', 'B x', 'B y', 'B z']
TINY = 2.0**-150                        # largest error for numbers below the normal range of single precision

# Columns. DIFF2, SUM2: sums of squares
N, DIFFERENT, LARGEST, DIFF2, SUM2 = range(5)
# what: kind and variable. n: how many numbers, different: how many of these are different,
# largest: largest difference relative to the number itself, rms: rms difference / rms value
Row = namedtuple('Row', 'what n different largest rms')


@njit(nogil=True, cache=True)
def add(x, y, sums, absolute=False):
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


def merge(total, sums):
    """Add the sums of one file to the total"""
    largest = max(total[LARGEST], sums[LARGEST])
    total += sums
    total[LARGEST] = largest


def _row(what, x):
    return Row(what, int(x[N]), int(x[DIFFERENT]), x[LARGEST], (x[DIFF2] / x[SUM2])**0.5 if x[SUM2] > 0 else 0.0)


def _name(names, k):
    return names[k] if k < len(names) else f'variable {k + 1}'


def _particle_name(k, mhd):
    """k: record in a particle file"""
    if k <= MASS:
        return f'part {PARTICLES[k - VELOCITY]}'
    return f'part tracer {_name(TRACER if mhd else TRACER[:5], k - FIRST_TRACER)}'


def rows(sums, boxlen):
    """sums: {(kind, number of the variable, or record in a particle file): columns}. Returns a list of Row"""
    found = []
    mhd = sum(kind == 'hydro' for kind, _ in sums) >= MHD
    hydro = HYDRO if mhd else HYDRO[:4] + HYDRO[-1:]
    for kind, names in (('hydro', hydro), ('grav', GRAVITY)):
        numbers = sorted(k for kind_k, k in sums if kind_k == kind)
        found += [_row(f'{kind} {_name(names, k)}', sums[kind, k]) for k in numbers]
    if ('part', 0) in sums:                             # the position is one row, relative to the box
        x = sum(sums['part', k] for k in range(3))
        largest = max(sums['part', k][LARGEST] for k in range(3))
        found.append(Row('part position (difference / box size)', int(x[N]), int(x[DIFFERENT]), largest / boxlen,
                         (x[DIFF2] / max(x[N], 1))**0.5 / boxlen))
    numbers = sorted(k for kind, k in sums if kind == 'part' and k >= VELOCITY)
    found += [_row(_particle_name(k, mhd), sums['part', k]) for k in numbers]
    return found


def table(rows):
    """Lines for the log file"""
    lines = ['                                              not identical   largest rel.   rms difference',
             'variable                                       of all [%]      difference     / rms value']
    lines += [f'{r.what:42s}{100 * r.different / max(r.n, 1):14.3f}{r.largest:17.2e}{r.rms:15.2e}'
              for r in rows if r.different]
    same = [r.what for r in rows if not r.different]
    return (lines if len(same) < len(rows) else []) + ([f'identical: {", ".join(same)}'] if same else [])
