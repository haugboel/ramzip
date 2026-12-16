"""The compressed file: a header, a sequence of compressed blocks, and an index at the end.

  magic (8 bytes) | blocks ... | index | meta (json) | footer

The index has one entry per block, identified by (name, rank, level, part). The footer gives the position
of the index and the meta data. All integers are little endian.
"""
import json
import os
import struct

import numpy as np

from ramzip.core.codec import pack, unpack
from ramzip.core.errors import RamzipError

MAGIC = b'RAMSESC1'
FORMAT = 1              # 'version' in the meta data. To be increased when the contents of the file change
FOOTER = struct.Struct('<qqq8s')        # offset of index, size of index, size of meta, magic
ENTRY = np.dtype([('name', 'S16'), ('rank', '<i4'), ('level', '<i2'), ('part', '<i2'),
                  ('offset', '<i8'), ('size', '<i8')])


class Writer:
    """Blocks are appended in the order they are added. The file gets its final name only when it is complete."""

    def __init__(self, filename):
        self.filename, self.tmpname = filename, filename + '.incomplete'
        self.file = open(self.tmpname, 'wb')
        self.file.write(MAGIC)
        self.entries, self.meta = [], {}

    def add(self, name, rank, level, buffers):
        """Add one compressed buffer, or a list of buffers that belong together"""
        if isinstance(buffers, bytes):
            buffers = [buffers]
        assert len(name) <= 16
        for part, data in enumerate(buffers):
            self.entries.append((name.encode(), rank, level, part, self.file.tell(), len(data)))
            self.file.write(data)

    def close(self):
        """Write index, meta data and footer. The file is still called .incomplete; see commit"""
        index = pack(np.array(self.entries, ENTRY).view('u1'), 3)
        meta = json.dumps({'version': FORMAT, **self.meta}).encode()
        offset = self.file.tell()
        self.file.write(index + meta + FOOTER.pack(offset, len(index), len(meta), MAGIC))
        self.file.flush()
        os.fsync(self.file.fileno())
        self.file.close()

    def commit(self):
        """Give the file its final name"""
        os.replace(self.tmpname, self.filename)
        folder = os.open(os.path.dirname(os.path.abspath(self.filename)), os.O_RDONLY)
        os.fsync(folder)                                # the new name is on disk too
        os.close(folder)

    def sizes(self):
        """Total compressed size per block name"""
        total = {}
        for name, *_, size in self.entries:
            total[name.decode()] = total.get(name.decode(), 0) + size
        return total


class Reader:
    """All functions can be used from several threads"""

    def __init__(self, filename):
        self.file = open(filename, 'rb', buffering=0)
        self.fd = self.file.fileno()
        size = os.fstat(self.fd).st_size
        if size < len(MAGIC) + FOOTER.size or os.pread(self.fd, 8, 0) != MAGIC:
            raise RamzipError(f"{filename} is not a ramzip'ed file")
        offset, nindex, nmeta, magic = FOOTER.unpack(os.pread(self.fd, FOOTER.size, size - FOOTER.size))
        if magic != MAGIC:
            raise RamzipError(f'{filename} is incomplete')
        index = unpack(os.pread(self.fd, nindex, offset), 'u1').view(ENTRY)
        self.meta = json.loads(os.pread(self.fd, nmeta, offset + nindex))
        if self.meta['version'] != FORMAT:
            raise RamzipError(f'{filename} has format version {self.meta["version"]}. '
                              f'This program reads version {FORMAT}')
        self.blocks = {}
        for name, rank, level, part, start, length in index.tolist():
            self.blocks.setdefault((name.decode(), rank, level), []).append((start, length))

    def has(self, name, rank, level=0):
        return (name, rank, level) in self.blocks

    def get(self, name, rank, level=0):
        """Returns the list of compressed buffers"""
        return [self._pread(start, length) for start, length in self.blocks[name, rank, level]]

    def array(self, name, rank, level=0, dtype='u1'):
        """Uncompress a block that has one buffer"""
        return unpack(self.get(name, rank, level)[0], dtype)

    def _pread(self, offset, length):
        """A single pread returns at most 2 GB"""
        parts = []
        while length > 0:
            data = os.pread(self.fd, min(length, 1 << 30), offset)
            if not data:
                raise RamzipError('Unexpected end of the compressed file')
            parts.append(data)
            offset, length = offset + len(data), length - len(data)
        return b''.join(parts)
