"""Predictions of variables from data that is restored earlier.

A prediction only has to be good, not exact, since the difference is stored. But it must give the same bits
when compressing and uncompressing, so never use fastmath here, and do not change the order of operations
without changing the version of the file format.

The functions up to 'acceleration' are for octs i0 <= i < i1, and return pred and mask, both (i1-i0, 8). mask tells if
there is a prediction. pred is 0 if not.
"""
import numpy as np
from numba import njit


@njit(nogil=True, cache=True)
def _no_prediction(n):
    return np.zeros((n, 8)), np.zeros((n, 8), np.bool_)


@njit(nogil=True, cache=True)
def mean_of_sons(son, f, i0, i1):
    """Refined cells are the average of their 8 sons (subroutine upl)"""
    pred, mask = _no_prediction(i1 - i0)
    for i in range(i0, i1):
        for c in range(8):
            s = son[i, c]
            mask[i - i0, c] = s >= 0
            if s >= 0:
                total = 0.0
                for k in range(8):
                    total += f[s, k]
                pred[i - i0, c] = total / 8.0
    return pred, mask


@njit(nogil=True, cache=True)
def velocity_of_sons(son, rho, v, i0, i1):
    """The momentum of refined cells is the average of their sons"""
    pred, mask = _no_prediction(i1 - i0)
    for i in range(i0, i1):
        for c in range(8):
            s = son[i, c]
            mask[i - i0, c] = s >= 0
            if s >= 0:
                total = 0.0
                for k in range(8):
                    total += rho[s, k] * v[s, k]
                pred[i - i0, c] = total / 8.0 / rho[i, c]
    return pred, mask


@njit(nogil=True, cache=True)
def left_face_of_sons(son, b, dim, i0, i1):
    """The left magnetic field of refined cells is the average over the four sons at that face"""
    bit = 1 << dim
    pred, mask = _no_prediction(i1 - i0)
    for i in range(i0, i1):
        for c in range(8):
            s = son[i, c]
            mask[i - i0, c] = s >= 0
            if s >= 0:
                total = 0.0
                for k in range(8):
                    if not k & bit:
                        total += b[s, k]
                pred[i - i0, c] = total / 4.0
    return pred, mask


@njit(nogil=True, cache=True)
def left_face_of_neighbour(nbor, bleft, dim, i0, i1):
    """The right magnetic field of a cell is the left field of the next cell"""
    bit = 1 << dim
    pred, mask = _no_prediction(i1 - i0)
    for i in range(i0, i1):
        for c in range(8):
            g = nbor[i, 2 * dim + 1] if c & bit else i
            mask[i - i0, c] = g >= 0
            if g >= 0:
                pred[i - i0, c] = bleft[g, c ^ bit]
    return pred, mask


@njit(nogil=True, cache=True)
def acceleration(key, father, nbor, phi, fx, fy, fz, l, dim, i0, i1):
    """Minus the gradient of the potential for octs on level l+1. Same operations as subroutine gradient_phi.
    Where the neighbouring oct is missing, the potential is extrapolated linearly from the father level, as
    in interpol_phi_single. This needs all three accelerations there.

    The acceleration in an output differs from this on levels where the next level is subcycled: RAMSES has
    then extrapolated phi in time before computing it (amr_step), but writes phi without extrapolation."""
    dx = 0.5**(l + 1)
    near, far = 0.5 * 4.0 / 3.0 / dx, 0.25 / 3.0 / dx
    bit = 1 << dim
    value = np.empty(4)
    pred, mask = _no_prediction(i1 - i0)
    for i in range(i0, i1):
        for c in range(8):
            mask[i - i0, c] = True
            for node in range(4):                               # cells at -1, +1, -2, +2
                side = node & 1
                at = ((c >> dim) & 1) + (2 * side - 1) * (1 + (node >> 1))
                g = i if 0 <= at <= 1 else nbor[i, 2 * dim + side]
                cell = (c & ~bit) | (at & 1) << dim
                if g >= 0:
                    value[node] = phi[g, cell]
                    continue
                f, fcell = father[i], key[i, 0] & 7                # the cell next to the father cell
                if ((fcell & bit) != 0) == (side == 1):
                    f = nbor[f, 2 * dim + side]
                fcell = fcell ^ bit
                if f < 0:
                    mask[i - i0, c] = False
                    break
                value[node] = (phi[f, fcell] - fx[f, fcell] * (((cell & 1) - 0.5) * dx)
                               - fy[f, fcell] * (((cell >> 1 & 1) - 0.5) * dx)
                               - fz[f, fcell] * (((cell >> 2 & 1) - 0.5) * dx))
            if mask[i - i0, c]:
                pred[i - i0, c] = near * (value[0] - value[1]) - far * (value[2] - value[3])
    return pred, mask


# What a tracer sees of the grid: variable a, a * b, or (a + b) / 2
VALUE, PRODUCT, MEAN = 0, 1, 2


@njit(nogil=True, cache=True)
def _descend(son, ix, iy, iz, l):
    """Oct containing cell (ix, iy, iz) of level l+1. -1 if it does not exist"""
    g = 0
    for s in range(l, 0, -1):
        g = son[g, (ix >> s & 1) | (iy >> s & 1) << 1 | (iz >> s & 1) << 2]
        if g < 0:
            return np.int64(-1)
    return np.int64(g)


@njit(nogil=True, cache=True)
def _cloud_in_cell(son, l, corner, r, kind, a, b):
    """Interpolate from the cells on level l+1 to position r, in cells relative to cell 'corner'.
    Same operations as subroutine trace1. Returns (value, all 8 cells exist)"""
    wrap = (np.int64(1) << (l + 1)) - 1
    total = 0.0
    lo, right = np.empty(3, np.int64), np.empty(3)
    for d in range(3):
        x = r[d] + 0.5
        lo[d] = np.int64(x)
        right[d] = x - lo[d]
    for k in range(8):
        w = 1.0
        for d in range(3):
            w = w * (right[d] if k >> d & 1 else 1.0 - right[d])
        ix = (corner[0] + lo[0] - 1 + (k & 1)) & wrap
        iy = (corner[1] + lo[1] - 1 + (k >> 1 & 1)) & wrap
        iz = (corner[2] + lo[2] - 1 + (k >> 2 & 1)) & wrap
        g = _descend(son, ix, iy, iz, l)
        if g < 0:
            return 0.0, False
        c = (ix & 1) | (iy & 1) << 1 | (iz & 1) << 2
        if kind == VALUE:
            f = a[g, c]
        elif kind == PRODUCT:
            f = a[g, c] * b[g, c]
        else:
            f = 0.5 * (a[g, c] + b[g, c])
        total += f * w
    return total, True


@njit(nogil=True, cache=True)
def find_leaf(son, nlevel, x):
    """The leaf cell at position x, with 0 <= x < 1. Returns oct g, its level l (from 0), and the cell c in the oct"""
    g, l = np.int64(0), 0
    while True:
        c = 0
        for d in range(3):
            c |= (np.int64(x[d] * 2.0**(l + 1)) & 1) << d
        s = son[g, c] if l + 1 < nlevel else -1
        if s < 0:
            return g, l, c
        g, l = np.int64(s), l + 1


@njit(nogil=True, cache=True)
def at_particles(son, nlevel, boxlen, pos, kind, a, b):
    """Hydro variables at particle positions (subroutine trace_variable): cloud-in-cell on the finest level
    with an oct around the particle, or one level coarser if a neighbouring cell is missing.
    pos is (3, n). Returns 0 for particles outside of the box."""
    pred = np.zeros(pos.shape[1])
    corner, o, r, x = np.empty(3, np.int64), np.empty(3, np.int64), np.empty(3), np.empty(3)
    for i in range(pos.shape[1]):
        inside = True
        for d in range(3):
            x[d] = pos[d, i] / boxlen
            inside = inside and x[d] >= 0.0 and x[d] < 1.0
        if not inside:
            continue
        _, l, _ = find_leaf(son, nlevel, x)
        dx = 0.5**(l + 1)
        for d in range(3):
            o[d] = np.int64(x[d] * 2.0**l)
            r[d] = (x[d] - ((o[d] + 0.5) / 2.0**l - 3.0 * dx)) / dx
            corner[d] = 2 * (o[d] - 1)
        value, ok = _cloud_in_cell(son, l, corner, r, kind, a, b)
        if not ok and l > 0:
            for d in range(3):
                r[d] = r[d] / 2.0
                corner[d] = o[d] - 1
            value, ok = _cloud_in_cell(son, l - 1, corner, r, kind, a, b)
        if ok:
            pred[i] = value
    return pred
