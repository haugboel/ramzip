"""Describe a ramzip'ed file, and the RAMSES run it comes from. The result is a dictionary, and printing it gives
the text of ramunzip -info."""
import os
import re

from ramzip.core.container import Reader
from ramzip.core.layout import ParticleLayout
from ramzip.core.restore import read_amr_header, read_heads
from ramzip.read.files import read_info

BITS = {'f4': '32 bit', 'f8': '64 bit'}
GRID_FILES = 'amr', 'hydro', 'grav'


def _precision(types):
    """types: {kind: type of the reals}. The grid files always have the same type"""
    text = f'grid variables {BITS[types["amr"]]}'
    return text + (f', particles {BITS[types["part"]]}' if 'part' in types else ', no particles')


def _strategy(meta, ntracer):
    """Returns a list with one line per kind of data"""
    options, source, stored = meta['options'], meta['source_type'], meta['dtype']
    if source['amr'] == stored['amr']:
        lines = [f'grid: {BITS[stored["amr"]]}, lossless']
    else:
        lines = [f'grid: rounded from {BITS[source["amr"]]} to {BITS[stored["amr"]]}']
    if 'grav' not in stored:
        lines.append('gravity: none in the output')
    elif options['gravity'] == 'potential':
        lines.append('gravity: only the potential. The acceleration is recomputed, and not exact')
    else:
        lines.append('gravity: potential and acceleration, as the grid')
    if 'part' not in stored:
        lines.append('particles: none in the output')
    elif options['particles'] == 'cell':
        lines.append(f'particles: leaf cell and {options["offset_bits"]}-bit offsets, id, 32-bit mass')
        lines.append('           velocity and hydro values are interpolated from the grid' if ntracer else
                     '           32-bit velocity')
    elif source['part'] == stored['part']:
        lines.append(f'particles: {BITS[stored["part"]]}, lossless')
    else:
        lines.append(f'particles: rounded from {BITS[source["part"]]} to {BITS[stored["part"]]}')
    return lines


def is_lossless(meta):
    """True if all files can be restored bitwise identical"""
    options = meta['options']
    return (meta['source_type'] == meta['dtype'] and ('grav' not in meta['dtype'] or options['gravity'] == 'full')
            and ('part' not in meta['dtype'] or options['particles'] != 'cell'))


class Description(dict):
    """What is in a compressed file. print gives a table"""

    def __str__(self):
        levels = f'{self["levelmin"]} to ' if self['levelmin'] else ''
        rows = [("ramzip'ed file", self['file']),
                ('output number', self['number']),
                ('time', f'{self["time"]:.15g}'),
                ('ranks', self['ranks']),
                ('levels', f'{levels}{self["levelmax"]} allowed, finest in use {self["finest_level"]}')]
        if 'part' in self['source_type']:
            rows.append(('tracer particles' if self['ntracer'] else 'particles', self['npart']))
        rows += [('RAMSES precision', _precision(self['source_type'])),
                 ('Hilbert keys', '128 bit (QUADHILBERT)' if self['hilbert_bits'] == 128 else '64 bit'),
                 ('size', f'{self["original_size"] / 1e6:.0f} MB -> {self["size"] / 1e6:.0f} MB, '
                          f'ratio {self["ratio"]:.2f}'),
                 ('restored files', 'bitwise identical to the original' if self['lossless'] else 'not identical')]
        rows += [('stored as' if i == 0 else '', line) for i, line in enumerate(self['stored_as'])]
        rows += [('files' if i == 0 else '', name) for i, name in enumerate(self['files'])]
        return '\n'.join(f'{name:18}{content}' for name, content in rows)


def describe(filename):
    """Returns a Description"""
    reader = Reader(filename)
    meta = reader.meta
    stems, ncpu = meta['stems'], meta['ncpu']
    head, run = read_amr_header(reader), read_info(reader)
    particles = []
    if 'part' in stems:
        particles = [ParticleLayout(h, meta['dtype']['part']) for h in read_heads(reader, 'part')]
    size = os.path.getsize(filename)
    return Description(
        file=filename, number=int(re.search(r'_(\d{5})', stems['amr'])[1]),
        time=head.time, ranks=ncpu,
        levelmin=int(run['levelmin']) if 'levelmin' in run else None, levelmax=head.nlevel,
        finest_level=max(level for name, _, level in reader.blocks if name == 'cpu_map'),
        npart=sum(p.npart for p in particles), ntracer=particles[0].ntracer if particles else 0,
        source_type=meta['source_type'], stored_type=meta['dtype'], hilbert_bits=128 if head.quad else 64,
        original_size=meta['original_size'], size=size, ratio=meta['original_size'] / size,
        lossless=is_lossless(meta), stored_as=_strategy(meta, particles[0].ntracer if particles else 0),
        files=meta['other'] + [f'{stems[kind]}00001 ... {ncpu:05d}' for kind in (*GRID_FILES, 'part') if kind in stems])
