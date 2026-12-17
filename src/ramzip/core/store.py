"""Write an output to a compressed file. restore.py does the reverse."""
import os

import numpy as np

from ramzip.core import codec, tracers
from ramzip.core.container import Writer
from ramzip.core.errors import RamzipError
from ramzip.core.layout import (FIRST_TRACER, AmrHeader, ParticleLayout, get_reals, header, open_words, read_amr_octs,
                                read_cells, real_type, reference, scan_directory)
from ramzip.core.model import (KEYS, Fields, bits, block_name, first_of_owner, gravity_steps, hydro_steps,
                               owned_mask)
from ramzip.core.output_io import checksum
from ramzip.core.tree import Tree
from ramzip.version import __version__

ENERGY = 4                                      # tracer variable that is predicted from the density


def _ratio(a, b):
    """a/b for the last element; 1 if that is not a useful number"""
    with np.errstate(all='ignore'):
        x = float(a.flat[-1] / b.flat[-1])
    return x if np.isfinite(x) else 1.0


def store(path, filename, options, pool, log):
    """Write filename.incomplete, without any test of the result. Returns the Writer"""
    output = _Store(path, filename, options, pool, log)
    output.write()
    return output.out


class _Store:
    """
    words[kind], heads[kind]   for each rank the file as 4-byte words, and its header, which is never rounded
    start[kind]                where the header ends in the file
    source_type, dtype[kind]   type of the reals in the file, and after rounding
    """

    def __init__(self, path, filename, options, pool, log):
        self.path, self.options, self.pool, self.log = path, options, pool, log
        self.zlevel = options['zstd_level']
        self.ncpu, self.stems, self.other = scan_directory(path)
        self.ranks = range(self.ncpu)
        self.names = {kind: [f'{stem}{r + 1:05d}' for r in self.ranks] for kind, stem in self.stems.items()}
        self.words = {kind: self.each(lambda r: open_words(os.path.join(path, self.names[kind][r])))
                      for kind in self.stems}
        self.has_particles = 'part' in self.stems
        self.in_cells = self.has_particles and options['particles'] == 'cell'

        grid, part = real_type(self.words['amr'][0], 'amr'), None
        if self.has_particles:
            part = real_type(self.words['part'][0], 'part')
        self.source_type = {kind: part if kind == 'part' else grid for kind in self.stems}
        self.dtype = {kind: 'f4' if options['particles' if kind == 'part' else 'grid'] == 'single' else source
                      for kind, source in self.source_type.items()}
        self.heads, self.start = {}, {}
        for kind in self.stems:
            source = self.source_type[kind]
            found = self.each(lambda r: header(self.words[kind][r], kind, source, source))
            self.heads[kind], self.start[kind] = zip(*found)
        self.out = Writer(filename)

    def write(self):
        self.write_checksums()
        self.write_tree()
        for kind in ('hydro', 'grav', 'part'):
            if kind in self.stems:
                self.add_heads(kind, self.heads[kind])
        if self.has_particles:
            self.write_particles()
        self.write_hydro()
        if 'grav' in self.stems:
            self.write_gravity()
        if self.has_particles:
            self.write_other_tracer_variables()
        for i, name in enumerate(self.other):
            with open(os.path.join(self.path, name), 'rb') as f:
                self.out.add('other', i, 0, self.pack(np.frombuffer(f.read(), 'u1')))
        self.out.close()

    # ---- tools

    def each(self, function):
        """Results of the function for all ranks, in parallel"""
        return list(self.pool.map(function, self.ranks))

    def pack(self, array):
        return codec.pack(array, self.zlevel)

    def add(self, name, level, code):
        """One block per rank. code(r) gives the compressed data, or None"""
        for r, data in enumerate(self.each(code)):
            if data is not None:
                self.out.add(name, r + 1, level, data)

    def add_octs(self, name, l, code):
        """The same for the octs on level l+1. code(r, i0, i1) is for the octs i0 <= i < i1, owned by rank r+1"""
        def code_rank(r):
            i0, i1 = self.tree.owned(l, r)
            return code(r, i0, i1) if i1 > i0 else None
        self.add(name, l + 1, code_rank)

    def add_heads(self, kind, heads):
        """Headers are nearly the same for all ranks"""
        def code(r):
            x = heads[r].copy()
            if r > 0:
                m = min(x.size, heads[0].size)
                x[:m] ^= heads[0][:m]
            return self.pack(x)
        self.add(f'head.{kind}', 0, code)

    # ---- parts of the output

    def write_checksums(self):
        """Fills the meta data, except for what is found later. Sizes and checksums are those of the files restored in
        the precision of the original"""
        self.log('checksums')
        no_checksum = {'part'} if self.in_cells else set()
        if self.options['gravity'] == 'potential':
            no_checksum.add('grav')
        sizes, checksums = {}, {}

        def summarize(kind, r):
            name, words, source = self.names[kind][r], self.words[kind][r], self.source_type[kind]
            if kind != 'amr':                           # the reals in amr files follow from the octree
                words = reference(words, kind, source, self.dtype[kind], source)
            sizes[name] = 4 * words.size
            if kind not in no_checksum:
                checksums[name] = checksum(words)
        for kind in self.stems:
            self.each(lambda r: summarize(kind, r))
        for name in self.other:
            sizes[name] = os.path.getsize(os.path.join(self.path, name))
            checksums[name] = checksum(os.path.join(self.path, name))
        original_size = sum(4 * w.size for words in self.words.values() for w in words) + \
            sum(sizes[name] for name in self.other)
        stored_options = {name: self.options[name] for name in
                          ('grid', 'gravity', 'particles', 'offset_bits', 'zstd_level')}
        self.out.meta.update(program=f'ramzip {__version__}', ncpu=self.ncpu, stems=self.stems, other=self.other,
                             options=stored_options, source_type=self.source_type, dtype=self.dtype,
                             original_size=original_size, sizes=sizes, checksums=checksums, energy_factor=0.0)

    def write_tree(self):
        self.log('octree')
        amr = self.amr = [AmrHeader.from_file(h) for h in self.heads['amr']]
        nlevel = self.nlevel = amr[0].nlevel
        if any(a.ncpu != self.ncpu or a.nlevel != nlevel for a in amr):
            raise RamzipError('The number of files does not agree with ncpu in the headers')
        counts = np.stack([a.numbl[:, r] for r, a in enumerate(amr)], axis=1)

        def read_octs(r):
            name = self.names['amr'][r]
            if 4 * amr[r].file_words() != self.out.meta['sizes'][name]:
                raise RamzipError(f'{name} has an unexpected size')
            n = amr[r].noct
            key, cpu_map, flag1 = np.empty((n, amr[r].key_words), 'i8'), np.empty((n, 8), 'i4'), np.empty((n, 8), 'i4')
            read_amr_octs(self.words['amr'][r], self.start['amr'][r], amr[r].numbl,
                          np.empty(0, self.source_type['amr']), key, cpu_map, flag1)
            return key, cpu_map, flag1, owned_mask(amr[r].numbl, r)
        octs = self.each(read_octs)
        tree = self.tree = Tree(counts, [key[owned] for key, _, _, owned in octs], self.pool)
        self.log(f'{sum(a.noct for a in amr)} octs in the files, {tree.noct} unique')

        # cpu_map and flag1 have the values of the owners
        cpu_map, flag1 = np.empty((tree.noct, 8), 'i4'), np.empty((tree.noct, 8), 'i4')

        def collect(r):
            """Returns the global numbers of all octs in the file"""
            key, cpu, flag, owned = octs[r]
            ends = np.concatenate(([0], np.cumsum(amr[r].numbl.sum(axis=1))))
            g = np.concatenate([tree.lookup(l, key[ends[l]:ends[l + 1]]) for l in range(nlevel)])
            cpu_map[g[owned]], flag1[g[owned]] = cpu[owned], flag[owned]
            return g
        gidx = self.each(collect)

        self.add_heads('amr', [a.blob for a in amr])
        self.add('numbl', 0, lambda r: self.pack(amr[r].numbl))
        for l in range(nlevel):
            for w in range(amr[0].key_words):
                self.add_octs(KEYS[w], l, lambda r, i0, i1: self.pack(np.diff(tree.key[i0:i1, w], prepend=0)))
            self.add_octs('refined', l, lambda r, i0, i1: self.pack(bits(tree.son[i0:i1] >= 0)))
            self.add_octs('border', l, lambda r, i0, i1: self.pack(bits(tree.nbor[i0:i1, 1::2] >= 0)))
            self.add_octs('cpu_map', l, lambda r, i0, i1: self.pack(cpu_map[i0:i1] - (r + 1)))
            self.add_octs('flag1', l, lambda r, i0, i1: self.pack(flag1[i0:i1] - (tree.son[i0:i1] >= 0)))

        def code_virtual(r):
            """Where virtual octs are among those of their owner"""
            first = first_of_owner(tree, amr[r].numbl)
            count = np.repeat(counts.ravel(), amr[r].numbl.ravel())
            number = gidx[r] - first
            if (number < 0).any() or (number >= count).any():
                raise RamzipError(f'{self.names["amr"][r]} has virtual octs that their owner does not have')
            owned = octs[r][3]
            return self.pack(np.diff(number[~owned], prepend=0).astype('i4'))

        def code_difference(x, full, r):
            diff = x - full[gidx[r]]
            return self.pack(diff) if diff.any() else None
        self.add('virtual', 0, code_virtual)
        self.add('cpu_map.virtual', 0, lambda r: code_difference(octs[r][1], cpu_map, r))
        self.add('flag1.virtual', 0, lambda r: code_difference(octs[r][2], flag1, r))

    def part_record(self, r, k):
        """Record k of a particle file, after rounding"""
        words, layout = self.words['part'][r], self.layout[r]
        data = np.empty(layout.n, layout.dtype(k))
        get_reals(words, self.source[r].position[k], data)
        return data

    def write_particles(self):
        """Everything except the tracer variables"""
        self.log('particles')
        self.layout = [ParticleLayout(h, self.dtype['part']) for h in self.heads['part']]       # after rounding
        self.source = [ParticleLayout(w, self.source_type['part']) for w in self.words['part']]
        if any(p.ntracer != self.layout[0].ntracer for p in self.layout):
            raise RamzipError('The number of tracer variables differs between ranks')
        tails = [w[p.position[-1]:] for w, p in zip(self.words['part'], self.source)]
        if not self.in_cells:
            for k in range(FIRST_TRACER):
                self.add('part', k, lambda r: self.pack(self.part_record(r, k)))
            self.add('part.tail', 0, lambda r: self.pack(tails[r]))
            self.position = self.each(lambda r: np.stack([self.part_record(r, k) for k in range(3)]))
            return
        tracers.check(tails)
        velocity = self.layout[0].ntracer == 0                  # not interpolated from the grid
        coded = self.each(lambda r: tracers.encode(self.tree, r, self.amr[r].boxlen, self.layout[r].npart,
                                                   lambda k: self.part_record(r, k), int(self.options['offset_bits']),
                                                   self.zlevel, velocity))
        for r, (blocks, _) in enumerate(coded):
            for name, level, data in blocks:
                self.out.add(name, r + 1, level, data)
        self.order = [order for _, order in coded]

    def read_variable(self, step):
        self.log(f'{step.kind} variable {step.ivar + 1}')
        size = np.dtype(self.source_type[step.kind]).itemsize // 4
        nvar = int(self.heads[step.kind][0][4])
        self.each(lambda r: read_cells(self.words[step.kind][r], self.start[step.kind][r], size, self.amr[r].numbl,
                                       nvar, step.ivar, r, self.tree.start[:, r].copy(), self.fields.slot[step.slot]))

    def add_variable(self, step):
        field = self.fields.slot[step.slot]
        for l in range(self.nlevel):
            self.add_octs(block_name(step), l, lambda r, i0, i1: codec.encode(
                field[i0:i1], *self.fields.predict(step, l, i0, i1), self.zlevel))

    def write_hydro(self):
        """All hydro variables, and the tracer variables that are predicted from them"""
        fields = self.fields = Fields(self.tree, self.dtype['hydro'])
        for step in hydro_steps(int(self.heads['hydro'][0][4])):
            self.read_variable(step)
            if step.rule == 'pressure':
                fields.pressure_factor = _ratio(fields.slot[step.slot], fields.slot['rho'])
            self.add_variable(step)
            if not self.has_particles or self.in_cells or not step.tracer:
                continue
            ivar, *what = step.tracer
            if ivar < self.layout[0].ntracer:
                self.add('part', FIRST_TRACER + ivar, lambda r: codec.encode(
                    self.part_record(r, FIRST_TRACER + ivar),
                    fields.at_particles(*what, self.amr[r].boxlen, self.position[r]), None, self.zlevel))
        self.out.meta['pressure_factor'] = fields.pressure_factor

    def write_gravity(self):
        self.fields.start_gravity()
        steps = gravity_steps(int(self.heads['grav'][0][4]))
        if self.options['gravity'] == 'potential':
            steps = steps[:1]
        for step in steps:
            self.read_variable(step)
        for step in steps:
            self.add_variable(step)

    def write_other_tracer_variables(self):
        """The energy, and variables that do not follow from the grid"""
        ntracer, record = self.layout[0].ntracer, self.part_record
        factor = 0.0
        if ntracer > ENERGY:
            factor = _ratio(record(0, FIRST_TRACER + ENERGY), record(0, FIRST_TRACER))
        self.out.meta['energy_factor'] = factor
        done = {step.tracer.ivar for step in hydro_steps(int(self.heads['hydro'][0][4])) if step.tracer}
        for ivar in sorted(set(range(ntracer)) - done):
            k = FIRST_TRACER + ivar
            if not self.in_cells:
                self.add('part', k, lambda r: codec.encode(record(r, k), factor * record(r, FIRST_TRACER), None,
                                                           self.zlevel))
            elif ivar != ENERGY or not all(self.each(
                    lambda r: np.allclose(record(r, k), factor * record(r, FIRST_TRACER), 1e-6, 0.0))):
                self.add('part', k, lambda r: self.pack(
                    record(r, k)[:self.layout[r].npart][self.order[r]].astype('f4')))
