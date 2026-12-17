"""Write the files of a restored output, or compare them with the original. See layout.py for the formats."""
import hashlib
import os
import threading

import numpy as np

from ramzip.core.layout import (FIRST_TRACER, ID, NHEAD, VELOCITY, compare_cells, get_reals, open_words, put_ints,
                                records, round_reals, write_cells)


class OutputWriter:
    """Writes the files of an output"""

    def __init__(self, path):
        self.path, self.maps = path, {}

    def create(self, name, kind, nwords, head):
        """Make a file with a known number of 4-byte words, and write the header"""
        self.maps[name] = np.asarray(np.memmap(os.path.join(self.path, name), '<i4', mode='w+', shape=(nwords,)))
        self.maps[name][:head.size] = head

    def put_octs(self, name, pos, words):
        """Everything after the header of an amr file"""
        self.maps[name][pos:] = words

    def put_record(self, name, k, pos, data):
        """Record k after the header of a particle file"""
        put_ints(self.maps[name], pos, np.ascontiguousarray(data).view('i4'))

    def put_particles(self, name, k, pos, data, dtype, accuracy=None):
        """Record k of particles in another order than the original. data: f8, or i4 for id and level.
        accuracy is for OutputChecker"""
        if data.size == 0:
            data = np.zeros(1, data.dtype)              # RAMSES writes one number if there are no particles
        if data.dtype != dtype:
            data = round_reals(data)
        self.put_record(name, k, pos, data)

    def put_tail(self, name, pos, words):
        """Everything after the known records of a particle file"""
        self.maps[name][pos:] = words

    def put_cells(self, name, pos, numbl, nvar, ivar, gidx, field, dtype, derived=False):
        """dtype: type of the reals in the file"""
        write_cells(self.maps[name], pos, np.empty(0, dtype), numbl, nvar, ivar, gidx, field)

    def put_bytes(self, name, data):
        with open(os.path.join(self.path, name), 'wb') as f:
            f.write(data)

    def close(self):
        self.maps.clear()


class OutputChecker:
    """Has the same methods as OutputWriter, but compares with the original output. The output must be restored in
    the precision of the original. The data are compared after rounding to the precision of the compressed file.
    Differences are reported in 'errors'"""

    def __init__(self, path, meta):
        """meta: the meta data of the compressed file"""
        self.path, self.sizes = path, meta['sizes']
        self.source_type, self.dtype = meta['source_type'], meta['dtype']       # before and after rounding
        self.offset_bits = int(meta['options']['offset_bits'])
        self.maps, self.start, self.order = {}, {}, {}      # for each file: words, end of the header, see put_particles
        self.errors, self.derived = [], {}                  # derived: sums for the difference of derived variables
        self.lock = threading.Lock()

    def create(self, name, kind, nwords, head):
        words = self.maps[name] = open_words(os.path.join(self.path, name))
        self.start[name] = records(words, NHEAD[kind])[1]
        self._compare(name, 'header', head, words[:self.start[name]])
        if 4 * nwords != self.sizes[name]:
            self._error(f'{name}: the size would be {4 * nwords}, expected {self.sizes[name]}')

    def put_octs(self, name, pos, words):
        """The positions of the octs follow from the octree, and are never rounded"""
        self._compare(name, 'octs', words, self.maps[name][pos:])

    def put_record(self, name, k, pos, data):
        expected = np.empty(data.size, self.dtype['part'] if data.dtype.kind == 'f' else data.dtype)
        get_reals(self.maps[name], self._find_record(name, k)[0] - 1, expected)
        self._compare(name, f'record {k + 1}', data.astype(expected.dtype).view('i4'), expected.view('i4'))

    def put_particles(self, name, k, pos, data, dtype, accuracy=None):
        """The first record must be the id, which is used to find the particles in the original.
        accuracy: None (identical, after rounding to single precision if real), 'derived' (only measure the difference),
        or for positions an array with the size of the cell that each particle is in"""
        start, n = self._find_record(name, k)
        original = self.maps[name][start:start + n]
        if data.dtype.kind == 'f':
            original = original.copy().view(dtype).astype('f8')
        original = original[:data.size]
        if k == ID:
            if np.unique(data).size != data.size:
                self._error(f'{name}: particle ids are not unique')
            self.order[name] = np.empty(data.size, 'i8')
            self.order[name][np.argsort(data, kind='stable')] = np.argsort(original, kind='stable')
        expected = original[self.order[name]]
        if accuracy is None:
            if data.dtype.kind == 'f':
                data, expected = data.astype('f4').view('i4'), expected.astype('f4').view('i4')
            self._compare(name, f'record {k + 1}', data, expected)
        elif isinstance(accuracy, str):
            what = f'tracer variable {k - FIRST_TRACER + 1}' if k >= FIRST_TRACER else \
                f'velocity {"xyz"[k - VELOCITY]} of particles'
            self._add_derived(what, ((data - expected)**2).sum(), (expected**2).sum())
        else:
            largest = (0.5**(self.offset_bits + 1) + 1e-9) * accuracy
            if (np.abs(data - expected) > largest).any() or \
                    (np.floor(data / accuracy) != np.floor(expected / accuracy)).any():
                self._error(f'{name}: positions differ too much')

    def put_tail(self, name, pos, words):
        """Only files that are not rounded can have anything here, see reference()"""
        if words.size:
            self._compare(name, 'last records', words, self.maps[name][pos:])

    def put_cells(self, name, pos, numbl, nvar, ivar, gidx, field, dtype, derived=False):
        size = np.dtype(self.source_type['hydro']).itemsize // 4
        bad, diff2, sum2 = compare_cells(self.maps[name], self.start[name], size, numbl, nvar, ivar, gidx, field)
        if derived:                                     # not expected to be equal
            self._add_derived(f'acceleration {"xyz"[ivar]}', diff2, sum2)
        elif bad:
            self._error(f'{name}: variable {ivar + 1} has {bad} differences')

    def put_bytes(self, name, data):
        with open(os.path.join(self.path, name), 'rb') as f:
            if f.read() != data:
                self._error(f'{name} differs')

    def close(self):
        self.maps.clear()

    def _find_record(self, name, k):
        """Start and number of words of record k after the header"""
        return records(self.maps[name], k + 1, self.start[name])[0][k]

    def _add_derived(self, what, diff2, sum2):
        with self.lock:
            total = self.derived.setdefault(what, [0.0, 0.0])
            total[0] += diff2
            total[1] += sum2

    def _compare(self, name, what, found, expected):
        if not np.array_equal(found, expected):
            self._error(f'{name}: {what} differs')

    def _error(self, text):
        with self.lock:
            self.errors.append(text)


def checksum(data):
    """data: array, or name of a file"""
    h = hashlib.blake2b(digest_size=16)
    if isinstance(data, str):
        with open(data, 'rb') as f:
            while part := f.read(1 << 24):
                h.update(part)
    else:
        h.update(np.ascontiguousarray(data).data)
    return h.hexdigest()
