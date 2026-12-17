"""All particles of an output. The same as from rd_particle in pyramses by Søren Frimann."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ramzip.core.container import Reader
from ramzip.core.layout import ParticleLayout, header
from ramzip.core.restore import read_heads, restore_particles
from ramzip.read.names import compressed_file
from ramzip.read.region import THREADS


class ParticleCollector:
    """Used by restore_particles instead of an OutputWriter. Puts the particles of all ranks in one array per record"""

    def __init__(self, npart, ntracer):
        self.end = np.cumsum(npart)
        self.begin = self.end - npart
        total = int(npart.sum())
        self.data = {'npart': total, 'ntracer': ntracer, 'ndim': 3,
                     'xp': np.empty((total, 3)), 'vp': np.empty((total, 3)), 'mp': np.empty(total),
                     'id': np.empty(total, 'i4'), 'level': np.empty(total, 'i4'), 'up': np.empty((total, ntracer))}
        d = self.data
        self.record = [*d['xp'].T, *d['vp'].T, d['mp'], d['id'], d['level'], *d['up'].T]    # in the order of the file

    def create(self, name, kind, nwords, head):
        pass

    def put_record(self, name, k, pos, data):
        r = int(name[-5:]) - 1
        begin, end = self.begin[r], self.end[r]
        self.record[k][begin:end] = data[:end - begin]          # ranks without particles have a record of length 1

    def put_particles(self, name, k, pos, data, dtype, accuracy=None):
        self.put_record(name, k, pos, data)

    def put_tail(self, name, pos, words):
        if words.size:
            raise NotImplementedError('Particle files with stars or RAMSES sink particles. Use ramunzip')


def read_particles(filename, icpu=1):
    """See particle. The complete grid is read too, since velocity and tracer variables are interpolated from it, or
    stored relative to it. With particles = cell the particles of a rank are sorted by cell"""
    reader = Reader(filename)
    meta = reader.meta
    if 'part' not in meta['stems']:
        raise FileNotFoundError(f'There are no particles in {filename}')
    heads = [header(h, 'part', meta['source_type']['part'], 'f8')[0] for h in read_heads(reader, 'part')]
    layout = [ParticleLayout(h, 'f8') for h in heads]
    npart = np.array([p.npart for p in layout])
    particles = ParticleCollector(npart, layout[0].ntracer)
    with ThreadPoolExecutor(THREADS) as pool:
        restore_particles(reader, particles, pool, 'double')
    result, skip = particles.data, int(npart[:icpu - 1].sum())
    if skip:
        result = {k: v[skip:] if isinstance(v, np.ndarray) else v for k, v in result.items()}
        result['npart'] -= skip
    return result


def particle(source, datadir='.', icpu=1):
    """All particles of rank icpu and higher.

    source: compressed file, or number of the output in folder datadir. Returns a dictionary: npart, ntracer, ndim,
    position xp (npart, 3), velocity vp (npart, 3), mass mp, id, level, and the hydro variables of
    tracers up (npart, ntracer)"""
    return read_particles(compressed_file(source, datadir), icpu)
