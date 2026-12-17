"""Rebuild an output from a compressed file. Also used to check a new compressed file. store.py does the reverse."""
import numpy as np

from ramzip.core import codec, tracers
from ramzip.core.layout import (FIRST_TRACER, ID, LEVEL, MASS, VELOCITY, AmrHeader, ParticleLayout, build_amr_octs,
                                cell_file_words, header)
from ramzip.core.model import (KEYS, Fields, bits, block_name, first_of_owner, gravity_steps, hydro_steps,
                               owned_mask)
from ramzip.core.predict import VALUE
from ramzip.core.tree import Tree


def output_types(meta, precision):
    """Type of the reals in each kind of restored file. precision: native (as the original), single or double"""
    return {kind: {'native': t, 'single': 'f4', 'double': 'f8'}[precision] for kind, t in meta['source_type'].items()}


def read_amr_header(reader):
    """AmrHeader of rank 1, in the precision of the original"""
    return AmrHeader(reader.array('head.amr', 1, dtype='i4'), reader.array('numbl', 1, dtype='i4'))


def read_heads(reader, kind):
    """Header records of all files of a kind, in the precision of the original. The others are stored as the
    difference with that of rank 1"""
    heads = [reader.array(f'head.{kind}', r + 1, dtype='i4') for r in range(reader.meta['ncpu'])]
    for x in heads[1:]:
        m = min(x.size, heads[0].size)
        x[:m] ^= heads[0][:m]
    return heads


def restore(reader, files, pool, precision, log):
    """Rebuild all files of an output. files: an OutputWriter or OutputChecker, see output_io.py.
    precision: of the restored files, see output_types"""
    output = _Restore(reader, files, pool, precision, log)
    output.find_octs_of_files()
    output.make_amr_files()
    output.make_cell_files()
    if output.has_particles:
        output.make_particle_files()
    output.restore_hydro()
    if 'grav' in output.stems:
        output.restore_gravity()
    if output.has_particles:
        output.restore_other_tracer_variables()
    for i, name in enumerate(reader.meta['other']):
        files.put_bytes(name, reader.array('other', i).tobytes())
    files.close()


def restore_particles(reader, files, pool, precision):
    """Only the particle files. The hydro variables must be restored too, but are not given to 'files'"""
    output = _Restore(reader, files, pool, precision, lambda text: None)
    output.make_particle_files()
    output.restore_hydro()
    output.restore_other_tracer_variables()


class _Restore:
    """
    dtype, types     type of the reals in the compressed file, and in the restored files
    amr[r], amr_out  AmrHeader in the precision of the original, and in that of the restored files
    heads[kind][r]   header of the restored hydro, grav and particle files
    gidx[r]          global numbers of the octs in the files of rank r+1
    stored, layout   ParticleLayout in the compressed file, and in the restored files
    position[r]      of the particles
    density[r]       first tracer variable
    """

    def __init__(self, reader, files, pool, precision, log):
        self.reader, self.files, self.pool, self.log = reader, files, pool, log
        self.meta, self.dtype, self.stems = reader.meta, reader.meta['dtype'], reader.meta['stems']
        self.types = output_types(self.meta, precision)
        self.ranks = range(self.meta['ncpu'])
        self.has_particles = 'part' in self.stems
        self.in_cells = self.has_particles and self.meta['options']['particles'] == 'cell'
        self.gidx = None                                # not needed for particles only

        log('octree')
        source = self.meta['source_type']
        self.heads = {kind: [header(h, kind, source[kind], self.types[kind])[0] for h in read_heads(reader, kind)]
                      for kind in self.stems if kind != 'amr'}
        amr = self.amr = [AmrHeader(h, reader.array('numbl', r + 1, dtype='i4'))
                          for r, h in enumerate(read_heads(reader, 'amr'))]
        self.amr_out = [a.convert(self.types['amr']) for a in amr]      # stops if the positions do not fit
        self.nlevel = amr[0].nlevel
        counts = np.stack([a.numbl[:, r] for r, a in enumerate(amr)], axis=1)

        def read_keys(r):
            levels = [l + 1 for l in range(self.nlevel) if counts[l, r]]
            words = [[np.cumsum(reader.array(name, r + 1, level, 'i8')) for level in levels]
                     for name in KEYS[:amr[r].key_words]]
            return np.stack([np.concatenate(x) if x else np.empty(0, 'i8') for x in words], axis=1)
        self.tree = Tree(counts, self.each(read_keys), pool)

    # ---- tools

    def each(self, function):
        """Results of the function for all ranks, in parallel"""
        return list(self.pool.map(function, self.ranks))

    def each_owned(self, l, function):
        """function(r, i0, i1) for the octs i0 <= i < i1 on level l+1 that rank r+1 owns"""
        def for_rank(r):
            i0, i1 = self.tree.owned(l, r)
            if i1 > i0:
                function(r, i0, i1)
        self.each(for_rank)

    def name(self, kind, r):
        return f'{self.stems[kind]}{r + 1:05d}'

    # ---- amr, hydro and grav files

    def find_octs_of_files(self):
        def find(r):
            g = first_of_owner(self.tree, self.amr[r].numbl)
            owned = owned_mask(self.amr[r].numbl, r)
            g[~owned] += np.cumsum(self.reader.array('virtual', r + 1, dtype='i4'), dtype='i8')
            g[owned] = np.concatenate([np.arange(*self.tree.owned(l, r)) for l in range(self.nlevel)])
            return g.astype('i4')
        self.gidx = self.each(find)

    def make_amr_files(self):
        self.log('amr files')
        tree, reader = self.tree, self.reader
        cpu_map, flag1 = np.empty((tree.noct, 8), 'i4'), np.empty((tree.noct, 8), 'i4')

        def read_maps(l):
            def read(r, i0, i1):
                refined, border = tree.son[i0:i1] >= 0, tree.nbor[i0:i1, 1::2] >= 0
                for name, flags in (('refined', refined), ('border', border)):
                    if not np.array_equal(reader.array(name, r + 1, l + 1), bits(flags)):
                        raise ValueError(f'Block {name} does not agree with the octree')
                cpu_map[i0:i1] = reader.array('cpu_map', r + 1, l + 1, 'i4').reshape(-1, 8) + (r + 1)
                flag1[i0:i1] = reader.array('flag1', r + 1, l + 1, 'i4').reshape(-1, 8) + refined
            self.each_owned(l, read)

        def values_in_file(name, full, r):
            x = full[self.gidx[r]]
            if reader.has(name + '.virtual', r + 1):
                x += reader.array(name + '.virtual', r + 1, dtype='i4').reshape(-1, 8)
            return x

        def build(r):
            amr, gidx = self.amr_out[r], self.gidx[r]
            head = amr.words()
            words = np.empty(amr.file_words() - head.size, 'i4')
            end = build_amr_octs(words, 0, amr.numbl, amr.ngridmax, gidx, np.argsort(gidx), tree.key, tree.father,
                                 tree.son, tree.nbor, values_in_file('cpu_map', cpu_map, r),
                                 values_in_file('flag1', flag1, r), np.empty(0, self.types['amr']))
            assert end == words.size
            self.files.create(self.name('amr', r), 'amr', head.size + words.size, head)
            self.files.put_octs(self.name('amr', r), head.size, words)
        for l in range(self.nlevel):
            read_maps(l)
        self.each(build)

    def make_cell_files(self):
        """The hydro and grav files, with only the header"""
        def create(kind, r):
            head = self.heads[kind][r]
            words = cell_file_words(head.size, self.amr[r].numbl, int(head[4]), self.types[kind])
            self.files.create(self.name(kind, r), kind, words, head)
        for kind in ('hydro', 'grav'):
            if kind in self.stems:
                self.each(lambda r: create(kind, r))

    def read_level(self, step, l):
        def read(r, i0, i1):
            buffers = self.reader.get(block_name(step), r + 1, l + 1)
            data = codec.decode(buffers, self.dtype[step.kind], lambda: self.fields.predict(step, l, i0, i1))
            self.fields.slot[step.slot][i0:i1] = data.reshape(-1, 8)
        self.each_owned(l, read)

    def derive_level(self, step, l):
        """For variables that are not stored: use the prediction itself"""
        def derive(r, i0, i1):
            pred, mask = self.fields.predict(step, l, i0, i1)
            if not mask.all():
                raise ValueError('The octree has neighbouring cells that differ by more than one level')
            self.fields.slot[step.slot][i0:i1] = pred
        self.each_owned(l, derive)

    def put_variable(self, step, derived=False):
        if self.gidx is None:
            return
        self.log(f'{step.kind} variable {step.ivar + 1}')
        heads, field, dtype = self.heads[step.kind], self.fields.slot[step.slot], self.types[step.kind]
        self.each(lambda r: self.files.put_cells(self.name(step.kind, r), heads[r].size, self.amr[r].numbl,
                                                 int(heads[r][4]), step.ivar, self.gidx[r], field, dtype, derived))

    def restore_hydro(self):
        """All hydro variables, and the tracer variables that follow from them"""
        self.fields = Fields(self.tree, self.dtype['hydro'], self.meta['pressure_factor'])
        for step in hydro_steps(int(self.heads['hydro'][0][4])):
            for l in reversed(range(self.nlevel)):      # refined cells are predicted from the next level
                self.read_level(step, l)
            self.put_variable(step)
            if self.in_cells and step.rule == 'velocity' and self.layout[0].ntracer:
                self.each(lambda r: self.put_particles(r, VELOCITY + step.dim, self.at_particles(
                    r, VALUE, step.slot, step.slot), 'derived'))
            if self.has_particles and step.tracer:
                self.restore_tracer_variable(*step.tracer)

    def restore_gravity(self):
        self.fields.start_gravity()
        potential, *acceleration = gravity_steps(int(self.heads['grav'][0][4]))
        for l in reversed(range(self.nlevel)):
            self.read_level(potential, l)
        self.put_variable(potential)
        derived = self.meta['options']['gravity'] == 'potential'
        for l in range(self.nlevel):                    # the prediction uses all directions on the previous level
            for step in acceleration:
                (self.derive_level if derived else self.read_level)(step, l)
        for step in acceleration:
            self.put_variable(step, derived)

    # ---- particle files

    def put_record(self, r, k, data):
        layout = self.layout[r]
        self.files.put_record(self.name('part', r), k, layout.position[k], data.astype(layout.dtype(k), copy=False))

    def put_particles(self, r, k, data, accuracy=None):
        """For particles = cell, where the particles have another order"""
        layout = self.layout[r]
        self.files.put_particles(self.name('part', r), k, layout.position[k], data, layout.dtype(k), accuracy)

    def make_particle_files(self):
        """Everything except the tracer variables"""
        self.log('particle files')
        self.stored = [ParticleLayout(h, self.dtype['part']) for h in self.heads['part']]
        self.layout = [ParticleLayout(h, self.types['part']) for h in self.heads['part']]
        self.position = self.each(self.make_file_in_cells if self.in_cells else self.make_file_with_records)
        self.density = [None] * len(self.ranks)

    def make_file_with_records(self, r):
        name, end = self.name('part', r), self.layout[r].position[-1]
        tail = self.reader.array('part.tail', r + 1, dtype='i4')
        if tail.size and self.types['part'] != self.meta['source_type']['part']:
            raise NotImplementedError('Converting particle files with stars or RAMSES sink particles')
        self.files.create(name, 'part', end + tail.size, self.heads['part'][r])
        self.files.put_tail(name, end, tail)
        data = [self.reader.array('part', r + 1, k, self.stored[r].dtype(k)) for k in range(FIRST_TRACER)]
        for k in range(FIRST_TRACER):
            self.put_record(r, k, data[k])
        return np.stack(data[:3])

    def make_file_in_cells(self, r):
        layout = self.layout[r]
        self.files.create(self.name('part', r), 'part', layout.position[-1], self.heads['part'][r])
        for k in (ID, LEVEL):                           # OutputChecker needs the id first
            self.put_particles(r, k, self.reader.array('part', r + 1, k, 'i4'))
        # The velocity of tracers is interpolated from the grid, see restore_hydro
        stored = [MASS] + ([] if layout.ntracer else [VELOCITY, VELOCITY + 1, VELOCITY + 2])
        for k in stored:
            self.put_particles(r, k, self.reader.array('part', r + 1, k, 'f4').astype('f8'))
        position, cell_size = tracers.decode_positions(self.reader, self.tree, r, self.amr[r].boxlen, layout.npart,
                                                       int(self.meta['options']['offset_bits']))
        for k in range(3):
            self.put_particles(r, k, position[k], cell_size)
        return position

    def at_particles(self, r, what, a, b):
        return self.fields.at_particles(what, a, b, self.amr[r].boxlen, self.position[r])

    def read_tracer(self, r, ivar, predict):
        """predict() is the prediction, which is only called if it was used"""
        buffers = self.reader.get('part', r + 1, FIRST_TRACER + ivar)
        data = codec.decode(buffers, self.dtype['part'], lambda: (predict(), None))
        self.put_record(r, FIRST_TRACER + ivar, data)
        return data

    def restore_tracer_variable(self, ivar, *what):
        """A variable that follows from the grid, or is stored relative to the value there"""
        if ivar >= self.layout[0].ntracer:
            return

        def put(r):
            if not self.in_cells:
                return self.read_tracer(r, ivar, lambda: self.at_particles(r, *what))
            data = self.at_particles(r, *what)
            self.put_particles(r, FIRST_TRACER + ivar, data, 'derived')
            return data
        found = self.each(put)
        if ivar == 0:
            self.density = found
            if self.in_cells and any((x <= 0).any() for x in found):
                raise ValueError('Failed to interpolate the density to the particles')

    def restore_other_tracer_variables(self):
        """The energy, and variables that do not follow from the grid"""
        factor = self.meta['energy_factor']
        done = {step.tracer.ivar for step in hydro_steps(int(self.heads['hydro'][0][4])) if step.tracer}

        def put(r, ivar):
            k = FIRST_TRACER + ivar
            if not self.in_cells:
                self.read_tracer(r, ivar, lambda: factor * self.density[r])
            elif self.reader.has('part', r + 1, k):
                self.put_particles(r, k, self.reader.array('part', r + 1, k, 'f4').astype('f8'))
            else:
                self.put_particles(r, k, factor * self.density[r], 'derived')
        for ivar in set(range(self.layout[0].ntracer)) - done:
            self.each(lambda r: put(r, ivar))
