"""Layout of the original RAMSES files, as written by patch/mhd/troels/output_{amr,hydro}.f90,
output_poisson.f90 and output_part.f90.

Files are seen as arrays of 4-byte integers. A Fortran record is a byte count, the data and the byte count
again. Files are written or compared by the classes in output_io.py. The order of the octs in the
files of a rank is: levels, then owner ranks, then the linked list.

Real numbers have 4 or 8 bytes. The compressed file describes a "reference" output: the original, after rounding
the real numbers in the data as requested in the options. The headers keep their precision. Everything that reads
from the original does the rounding on the way, record by record, so there is never a rounded copy of the output.
'dtype' is the type after rounding.

  gidx   global numbers of all octs in the files of a rank, in file order
  numbl  (nlevel, ncpu) number of octs per level and owner
"""
import os
import re

import numpy as np
from numba import njit

from ramzip.core.errors import RamzipError
from ramzip.core.tree import coordinate, max_level, set_key

AMR_RECORDS = 29                                # records before the first oct
HEADL, NUMBL = 19, 21                           # position of these among them. 20 is taill
NHEAD = {'amr': AMR_RECORDS, 'hydro': 6, 'grav': 4, 'part': 8}      # header records
# Header records with real numbers. bound_key is not one of them, since it has its own precision in RAMSES
REAL = {'amr': {7, 9, 10, 11, 12, 13, 15, 16, 17, 18}, 'hydro': {5}, 'grav': set(), 'part': {5, 6}}
BOXLEN, TIME = 7, 11
BOUND_KEY = 25                                  # overload, ndomain, bound_key, and integers
MAX_LEVEL_SINGLE = 24                           # positions of octs on finer levels need more than 24 bits
# Records in a particle file after the header, see ParticleLayout. 0 to 2 is the position
VELOCITY, MASS, ID, LEVEL, FIRST_TRACER = 3, 6, 7, 8, 9


def number_of_ranks(path):
    """ncpu in the amr file of rank 1. It must be the same in the info file"""
    names = sorted(os.listdir(path))
    amr = [name for name in names if re.fullmatch(r'amr_\d{5}\.out00001', name)]
    if len(amr) != 1:
        raise ValueError(f'No amr file of rank 1 in {path}')
    start = np.fromfile(os.path.join(path, amr[0]), '<i4', 3)
    if start.size < 3 or start[0] != 4 or start[2] != 4 or start[1] < 1:
        raise ValueError(f'{amr[0]} does not start with the number of ranks')
    ncpu = int(start[1])
    for name in names:
        if re.fullmatch(r'info_\d{5}\.txt', name):
            with open(os.path.join(path, name)) as f:
                found = re.search(r'(?m)^\s*ncpu\s*=\s*(\d+)', f.read())
            if not found or int(found[1]) != ncpu:
                raise ValueError(f'The number of ranks in {name} is not {ncpu}, as in {amr[0]}')
    return ncpu


def scan_directory(path):
    """Returns (number of ranks, {kind: name without rank number}, list of other files).
    Files with a higher rank number are left from a run on more ranks. They do not belong to the output: ignored"""
    ncpu = number_of_ranks(path)
    ranks, stems, other = {}, {}, []
    for name in sorted(os.listdir(path)):
        if not os.path.isfile(os.path.join(path, name)) or os.path.islink(os.path.join(path, name)):
            raise NotImplementedError(f'{name} is not a regular file')
        m = re.fullmatch(r'((amr|hydro|grav|part)_\d{5}\.out)(\d{5})', name)
        if not m:
            other.append(name)
        elif int(m[3]) <= ncpu:
            if stems.setdefault(m[2], m[1]) != m[1]:
                raise ValueError(f'Files from different outputs: {m[1]} and {stems[m[2]]}')
            ranks.setdefault(m[2], []).append(int(m[3]))
    if 'amr' not in ranks or 'hydro' not in ranks:
        raise ValueError(f'No amr and hydro files in {path}')
    for kind, r in ranks.items():
        if sorted(r) != list(range(1, ncpu + 1)):
            raise ValueError(f'The {kind} files do not cover all {ncpu} ranks')
    return ncpu, stems, other


def open_words(path):
    """Memory map a file as 4-byte integers"""
    if os.path.getsize(path) % 4:
        raise NotImplementedError(f'The size of {path} is not a multiple of 4')
    return np.asarray(np.memmap(path, '<i4', mode='r'))     # numba does not take memmap objects


def records(words, count, pos=0):
    """Returns a list with (start, number of words) of the data in the next records, and the end position"""
    out = []
    for _ in range(count):
        n = int(words[pos])
        if n < 0 or n % 4 or words[pos + n // 4 + 1] != n:
            raise ValueError(f'Bad record marker at byte {4 * pos}')
        out.append((pos + 1, n // 4))
        pos += n // 4 + 2
    return out, pos


def real_type(words, kind):
    """Type of the real numbers in an amr or part file"""
    if kind == 'amr':
        nbytes = 4 * records(words, AMR_RECORDS)[0][BOXLEN][1]
    else:
        rec, _ = records(words, NHEAD['part'] + 1)
        nbytes = 4 * rec[-1][1] // max(1, int(words[rec[2][0]]))        # first position record / npart
    if nbytes not in (4, 8):
        raise ValueError(f'Real numbers with {nbytes} bytes in the {kind} files')
    return f'f{nbytes}'


def header(words, kind, source_type, dtype, nrecord=None):
    """Returns the header records of a file, with reals converted from source_type to dtype, and where they end in it.
    nrecord: for the blob of AmrHeader, which has fewer records, but the reals in the same ones"""
    rec, end = records(words, nrecord or NHEAD[kind])
    parts = []
    for k, (start, n) in enumerate(rec):
        x = words[start:start + n]
        if k in REAL[kind] and source_type != dtype:
            x = x.copy().view(source_type)
            x = (round_reals(x) if dtype == 'f4' else x.astype(dtype)).view('i4')
        parts += [[4 * x.size], x, [4 * x.size]]
    return np.concatenate(parts).astype('i4'), end


@njit(nogil=True, cache=True)
def round_reals(x):
    """Doubles to single precision. Stops if a number is too large for that"""
    out = np.empty(x.size, np.float32)
    for i in range(x.size):
        out[i] = x[i]
        if np.isinf(out[i]) and not np.isinf(x[i]):
            raise OverflowError('A number is too large for single precision')
    return out


@njit(nogil=True, cache=True)
def get_reals(w, pos, out):
    """Read the record with reals at w[pos] into out, rounding doubles if out is single precision"""
    n, size = out.size, out.itemsize
    if w[pos] == size * n:                              # same precision: copy the bits
        bits, m = out.view(np.int32), size // 4 * n
        bits[:] = w[pos + 1:pos + 1 + m]
    elif w[pos] == 8 * n:
        m = 2 * n
        out[:] = round_reals(w[pos + 1:pos + 1 + m].copy().view(np.float64))
    else:
        raise ValueError('Unexpected record length')
    if w[pos + m + 1] != w[pos]:
        raise ValueError('Unexpected record length')


@njit(nogil=True, cache=True)
def _round_records(w, pos, out, end, is_real, cells, widen):
    """Copy all records from w[pos] to out[end], rounding those with is_real[record number], and with widen writing
    them in double precision again. The pattern starts again at the end of is_real or, in hydro and grav files
    (cells), after a block without octs"""
    k = 0
    while pos < w.size:
        n = w[pos] // 4
        x = w[pos + 1:pos + 1 + n]
        if is_real[k]:
            rounded = round_reals(x.copy().view(np.float64))
            x = rounded.astype(np.float64).view(np.int32) if widen else rounded.view(np.int32)
        out[end] = out[end + x.size + 1] = 4 * x.size
        out[end + 1:end + 1 + x.size] = x
        pos, end, k = pos + n + 2, end + x.size + 2, k + 1
        if k == is_real.size or (cells and k == 2 and w[pos - 2] == 0):
            k = 0
    return end


def reference(words, kind, source_type, dtype, out_type=None):
    """The complete contents of a file after rounding all reals from source_type to dtype. They are written as
    out_type: dtype (the default) or source_type. The reals in the header are not rounded, only written as out_type"""
    out_type = out_type or dtype
    if source_type == dtype:
        return words
    head, pos = header(words, kind, source_type, out_type)
    if kind == 'amr':
        is_real = [0] * 3 + [1] * 3 + [0] * 31
    elif kind == 'part':
        ntracer = ParticleLayout(head, dtype).ntracer
        is_real = [1] * ID + [0] * 2 + [1] * ntracer
        if records(words, len(is_real), pos)[1] != words.size:
            raise NotImplementedError('Rounding of particle files with stars or RAMSES sink particles')
    else:
        is_real = [0] * 2 + [1] * 8 * int(head[4])
    out = np.empty(words.size, 'i4')
    out[:head.size] = head
    cells, widen = kind in ('hydro', 'grav'), out_type != dtype
    end = _round_records(words, pos, out, head.size, np.array(is_real, '?'), cells, widen)
    return out[:end]


class ParticleLayout:
    """Position of the records in a particle file: x (3), v (3), mass, id, level and the tracer variables"""

    def __init__(self, head, dtype):
        """head: the header records. dtype: type of the reals in the file"""
        rec, start = records(head, NHEAD['part'])
        npart, nsink = (int(head[rec[k][0]]) for k in (2, 7))
        self.real = dtype
        self.npart = npart
        self.n = max(1, npart)                  # a record of length 1 is written if there are no particles
        self.ntracer = max(0, -nsink)           # with tracers RAMSES writes minus the number of variables here
        self.nrecord = FIRST_TRACER + self.ntracer
        self.position = [start]                 # first word of each record, and the end
        for k in range(self.nrecord):
            self.position.append(self.position[-1] + self.length(k) + 2)

    def dtype(self, k):
        return 'i4' if k in (ID, LEVEL) else self.real

    def length(self, k):
        """Size of the data in words"""
        return self.n * np.dtype(self.dtype(k)).itemsize // 4


class AmrHeader:
    """The records before the first oct"""

    def __init__(self, blob, numbl):
        """numbl: number of octs per level and owner. blob: all records, except headl, taill and numbl"""
        rec, _ = records(blob, AMR_RECORDS - 3)
        value = [blob[s:s + n] for s, n in rec]
        self.ncpu, ndim, self.nlevel, self.ngridmax, nboundary = (int(value[k][0]) for k in (0, 1, 3, 4, 5))
        ordering = value[HEADL + 2].tobytes().decode().strip()
        if ndim != 3 or value[2].tolist() != [1, 1, 1] or nboundary != 0 or ordering != 'hilbert':
            raise NotImplementedError('Only 3D, periodic, nx=ny=nz=1 outputs with hilbert ordering are supported')
        self.blob = blob
        self.cut = rec[HEADL][0] - 1                        # where headl, taill and numbl belong
        self.real = f'f{4 * value[BOXLEN].size}'
        self.boxlen, self.time = (float(value[k].view(self.real)[0]) for k in (BOXLEN, TIME))
        self.quad = self._quadhilbert(value[BOUND_KEY - 3])
        self.key_words = 2 if self.quad or self.nlevel > max_level(1) else 1
        self.numbl = np.array(numbl, 'i4').reshape(self.nlevel, self.ncpu)
        self.noct = int(self.numbl.sum())
        finest = int(np.flatnonzero(self.numbl.any(axis=1))[-1]) + 1
        if self.real == 'f4' and finest > MAX_LEVEL_SINGLE:
            raise RamzipError(f'There are octs on level {finest}. Their positions do not fit in single precision, '
                              f'which works to level {MAX_LEVEL_SINGLE}')

    @classmethod
    def from_file(cls, words):
        """words: the header records of an amr file"""
        rec, end = records(words, AMR_RECORDS)
        start, n = rec[NUMBL]
        blob = np.concatenate((words[:rec[HEADL][0] - 1], words[start + n + 1:end]))
        return cls(blob, words[start:start + n])

    def _quadhilbert(self, value):
        """RAMSES compiled with QUADHILBERT has 128-bit Peano-Hilbert keys. Seen from the size of bound_key"""
        overload, ndomain = int(value[0]), int(value[1])
        nbytes = 4 * (value.size - 2 - 2 * ndomain - overload * self.ncpu) / (ndomain + 1)
        if nbytes not in (8, 16):
            raise ValueError(f'Peano-Hilbert keys with {nbytes} bytes')
        return nbytes == 16

    def convert(self, dtype):
        """The same header with its reals in another precision"""
        return AmrHeader(header(self.blob, 'amr', self.real, dtype, AMR_RECORDS - 3)[0], self.numbl)

    def words(self):
        """Rebuild all header records. Octs are numbered sequentially, so headl and taill follow from numbl"""
        n = self.numbl.ravel()
        tail = np.cumsum(n, dtype='i8')
        nbytes = 4 * n.size
        parts = [self.blob[:self.cut]]
        for x in (np.where(n > 0, tail - n + 1, 0), np.where(n > 0, tail, 0), n):
            parts += [[nbytes], x, [nbytes]]
        return np.concatenate(parts + [self.blob[self.cut:]]).astype('i4')

    def file_words(self):
        """Size of the complete amr file"""
        blocks = int(np.count_nonzero(self.numbl))
        return self.blob.size + 3 * (self.numbl.size + 2) + amr_oct_words(self.noct, blocks, self.real)


# ---------------------------------------------------------------- amr files

def amr_oct_words(noct, blocks, dtype):
    """Size of all oct records: 34 with integers and 3 with reals per block of octs"""
    return (34 + 3 * np.dtype(dtype).itemsize // 4) * noct + 74 * blocks


@njit(nogil=True, cache=True)
def read_amr_octs(w, pos, numbl, position, key, cpu_map, flag1):
    """Read the parts of the oct records that the rest follows from. Positions become Morton keys.
    position is an empty array with the type of the reals in the file"""
    size = position.itemsize // 4
    first = 0
    for l in range(numbl.shape[0]):
        for b in range(numbl.shape[1]):
            n = numbl[l, b]
            if n == 0:
                continue
            xg = np.empty(n, position.dtype)
            ixyz = np.empty((3, n), np.int64)
            p = pos + 3 * (n + 2)                                       # skip grid index, next and prev
            for d in range(3):
                get_reals(w, p, xg)
                p += size * n + 2
                for i in range(n):
                    ixyz[d, i] = np.int64(np.floor(xg[i] * 2.0**l))
            for i in range(n):
                set_key(key, first + i, ixyz[0, i], ixyz[1, i], ixyz[2, i])
            p += 15 * (n + 2)                                           # skip father, nbor and son
            for c in range(8):
                for i in range(n):
                    cpu_map[first + i, c] = w[p + c * (n + 2) + 1 + i]
                    flag1[first + i, c] = w[p + (8 + c) * (n + 2) + 1 + i]
            pos = p + 16 * (n + 2)
            first += n
    return pos


@njit(nogil=True, cache=True)
def put_ints(w, pos, x):
    """Write a record at w[pos]. Returns the position of the next one"""
    n = x.size
    w[pos] = 4 * n
    for i in range(n):
        w[pos + 1 + i] = x[i]
    w[pos + n + 1] = 4 * n
    return pos + n + 2


@njit(nogil=True, cache=True)
def build_amr_octs(w, pos, numbl, ngridmax, gidx, order, key, father, son, nbor, cpu_map, flag1, position):
    """Build all oct records of an amr file. Grid number i+1 is the i'th oct in the file, and a cell index is
    1 + cell*ngridmax + grid number (ncoarse=1). order sorts gidx; cpu_map and flag1 are in file order.
    position is an empty array with the type of the reals in the file"""
    def local(g):
        """Grid number of a global oct in this file. 0 if the rank does not have it"""
        if g < 0:
            return 0
        lo, hi = 0, order.size
        while lo < hi:
            mid = (lo + hi) >> 1
            if gidx[order[mid]] < g:
                lo = mid + 1
            else:
                hi = mid
        return order[lo] + 1 if lo < order.size and gidx[order[lo]] == g else 0

    first = 0
    for l in range(numbl.shape[0]):
        for b in range(numbl.shape[1]):
            n = numbl[l, b]
            if n == 0:
                continue
            g = gidx[first:first + n]
            grid = np.arange(first + 1, first + n + 1)
            after, before = grid + 1, grid - 1                          # the linked list
            after[-1] = before[0] = 0
            for x in (grid, after, before):
                pos = put_ints(w, pos, x)
            v = np.empty(n, np.int32)
            xg = np.empty(n, position.dtype)
            for d in range(3):
                for i in range(n):
                    xg[i] = (coordinate(key, g[i], d) + 0.5) / 2.0**l
                pos = put_ints(w, pos, xg.view(np.int32))
            for d in range(-1, 6):                                      # father cell, then its neighbours
                for i in range(n):
                    v[i] = 1
                    if l > 0:
                        f, cell = np.int64(father[g[i]]), key[g[i], 0] & 7
                        if d >= 0:
                            bit = 1 << (d >> 1)
                            if ((cell & bit) != 0) == (d & 1):
                                f = nbor[f, d]
                            cell = cell ^ bit
                        f = local(f)
                        v[i] = 1 + cell * ngridmax + f if f > 0 else 0
                pos = put_ints(w, pos, v)
            for c in range(8):
                for i in range(n):
                    v[i] = local(son[g[i], c])
                pos = put_ints(w, pos, v)
            for x in (cpu_map, flag1):
                for c in range(8):
                    for i in range(n):
                        v[i] = x[first + i, c]
                    pos = put_ints(w, pos, v)
            first += n
    return pos


# ---------------------------------------------------------------- hydro and grav files

def cell_file_words(head, numbl, nvar, dtype):
    """Size of a hydro or grav file with the given number of header words"""
    blocks = int(np.count_nonzero(numbl))
    return head + 6 * numbl.size + 8 * nvar * (np.dtype(dtype).itemsize // 4 * int(numbl.sum()) + 2 * blocks)


# The next functions visit variable ivar of all blocks of octs. Each cell c has its own record for each variable.
# size is the number of 4-byte words per real number in the file.

@njit(nogil=True, cache=True)
def read_cells(w, pos, size, numbl, nvar, ivar, rank, start, field):
    """Read variable ivar in the octs owned by the rank into the global field (noct, 8)"""
    for l in range(numbl.shape[0]):
        for b in range(numbl.shape[1]):
            n = numbl[l, b]
            pos += 6
            if n == 0:
                continue
            if b == rank:
                x = np.empty(n, field.dtype)
                for c in range(8):
                    get_reals(w, pos + (c * nvar + ivar) * (size * n + 2), x)
                    for i in range(n):
                        field[start[l] + i, c] = x[i]
            pos += 8 * nvar * (size * n + 2)


@njit(nogil=True, cache=True)
def write_cells(w, pos, real, numbl, nvar, ivar, gidx, field):
    """Write variable ivar for all octs in the file. The small headers of each block come with variable 0.
    real: empty array with the type of the reals in the file"""
    first, size = 0, real.itemsize // 4
    for l in range(numbl.shape[0]):
        for b in range(numbl.shape[1]):
            n = numbl[l, b]
            if ivar == 0:
                w[pos], w[pos + 1], w[pos + 2] = 4, l + 1, 4
                w[pos + 3], w[pos + 4], w[pos + 5] = 4, n, 4
            pos += 6
            if n == 0:
                continue
            x = np.empty(n, real.dtype)
            for c in range(8):
                for i in range(n):
                    x[i] = field[gidx[first + i], c]
                    if np.isinf(x[i]) and not np.isinf(field[gidx[first + i], c]):
                        raise OverflowError('A number is too large for single precision')
                put_ints(w, pos + (c * nvar + ivar) * (size * n + 2), x.view(np.int32))
            first += n
            pos += 8 * nvar * (size * n + 2)


@njit(nogil=True, cache=True)
def compare_cells(w, pos, size, numbl, nvar, ivar, gidx, field):
    """Compare what write_cells would write with the (rounded) contents of the file. Returns the number of
    differences, the sum of the squared differences between the values, and the sum of the squared values"""
    first = bad = 0
    diff2 = sum2 = 0.0
    for l in range(numbl.shape[0]):
        for b in range(numbl.shape[1]):
            n = numbl[l, b]
            if ivar == 0:
                bad += w[pos] != 4 or w[pos + 1] != l + 1 or w[pos + 2] != 4
                bad += w[pos + 3] != 4 or w[pos + 4] != n or w[pos + 5] != 4
            pos += 6
            if n == 0:
                continue
            x, y = np.empty(n, field.dtype), np.empty(n, field.dtype)
            for c in range(8):
                for i in range(n):
                    x[i] = field[gidx[first + i], c]
                get_reals(w, pos + (c * nvar + ivar) * (size * n + 2), y)
                x_bits, y_bits = x.view(np.int32), y.view(np.int32)
                for i in range(x_bits.size):
                    bad += x_bits[i] != y_bits[i]
                for i in range(n):
                    diff2 += (np.float64(x[i]) - y[i])**2
                    sum2 += np.float64(y[i])**2
            first += n
            pos += 8 * nvar * (size * n + 2)
    return bad, diff2, sum2
