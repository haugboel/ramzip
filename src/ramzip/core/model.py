"""What store.py and restore.py have in common: the order in which variables are treated, how each one is predicted,
and the names of the blocks in the compressed file.

Blocks (name, rank, level). All integers are stored as 4 bytes, except key.
  head.<kind>      header records of an original file, as difference (xor) with those of rank 1
  numbl            number of octs per level and owner in the files of this rank
  key, key.high    Morton keys of the owned octs of a level, as differences. key.high: second word, see tree.py
  refined          one byte per owned oct: bit c is set if cell c is refined
  border           one byte per owned oct: bit d is set if there is an oct at the right side in direction d.
                   These two follow from the keys. They let read/region.py read a part of the box
  virtual          position of each virtual oct among the octs of its owner on that level, as differences
  cpu_map          owner of each cell minus the owner of the oct
  flag1            flag1 minus (1 if the cell is refined, else 0)
  cpu_map.virtual, flag1.virtual
                   difference between virtual octs and the owner's octs; only if there is any
  hydro.NN, grav.NN  variable NN of owned octs, see codec.encode. The potential is grav.04; the acceleration
                   (grav.01 to 03) is missing if gravity = potential
  part             record 'level' of the particle file, counted from 0 after the header
  part.tail        everything after the known particle records
  part.count, part.offset (level = direction)
                   only for particles = cell, see tracers.py. Then 'part' has the records id, level and mass, the
                   velocity if there are no tracer variables, and tracer variables that do not follow from the grid
  other            file number 'rank' that does not belong to a rank
"""
from collections import namedtuple

import numpy as np

from ramzip.core import predict

KEYS = ('key', 'key.high')
MHD = 11            # Outputs with this many hydro variables or more are MHD. Pure hydro with 6 passive scalars would
                    # look the same; newer RAMSES versions write a hydro descriptor that tells, once we support it

# How a variable is predicted.
# kind: hydro or grav. ivar: number in the file. slot: array that holds it, see Fields. rule: see Fields.predict.
# dim: direction. tracer: the variable in the particle files that follows from this one, or None
Step = namedtuple('Step', 'kind ivar slot rule dim tracer')
# ivar: number of the tracer variable. It is interpolated from the arrays a and b: what is VALUE, PRODUCT or MEAN
Tracer = namedtuple('Tracer', 'ivar what a b')


def hydro_steps(nvar):
    """Order of the variables. Only three are held in memory at a time: rho and the slots a and b.
    MHD files have density, velocity, B on the left and right faces, pressure and passive scalars. The tracer
    variables are density, momentum, energy, B in the cell and the scalars. Pure hydro has no B"""
    mhd = nvar >= MHD
    first_scalar = MHD if mhd else 5
    steps = [Step('hydro', 0, 'rho', 'sons', 0, Tracer(0, predict.VALUE, 'rho', 'rho'))]
    for d in range(3):
        steps.append(Step('hydro', 1 + d, 'a', 'velocity', d, Tracer(1 + d, predict.PRODUCT, 'a', 'rho')))
    for d in range(3 if mhd else 0):
        steps.append(Step('hydro', 4 + d, 'a', 'left', d, None))
        steps.append(Step('hydro', 7 + d, 'b', 'right', d, Tracer(5 + d, predict.MEAN, 'a', 'b')))
    steps.append(Step('hydro', first_scalar - 1, 'a', 'pressure', 0, None))
    for s in range(nvar - first_scalar):
        tracer = (8 if mhd else 5) + s                  # after the energy, and B in MHD
        steps.append(Step('hydro', first_scalar + s, 'a', 'sons', 0, Tracer(tracer, predict.VALUE, 'a', 'a')))
    return steps


def gravity_steps(nvar):
    """The potential, then the acceleration. All four are in memory at the same time"""
    if nvar != 4:
        raise NotImplementedError('Expected 4 variables in the grav files')
    return [Step('grav', 3, 'phi', 'sons', 0, None)] + \
           [Step('grav', d, f'f{d}', 'acceleration', d, None) for d in range(3)]


def block_name(step):
    return f'{step.kind}.{step.ivar + 1:02d}'


def bits(flags):
    """(n, up to 8) logicals to n bytes. The first is the lowest bit"""
    return np.packbits(flags, axis=1, bitorder='little')[:, 0]


class Fields:
    """Global arrays (noct, 8) for the variables being treated"""

    def __init__(self, tree, dtype, pressure_factor=None):
        self.tree, self.dtype, self.pressure_factor = tree, dtype, pressure_factor
        self.slot = {name: self._new() for name in ('rho', 'a', 'b')}

    def _new(self):
        return np.empty((self.tree.noct, 8), self.dtype)

    def start_gravity(self):
        """The hydro variables are no longer needed. Use the arrays for gravity, and add one"""
        self.slot = dict(zip(('phi', 'f0', 'f1', 'f2'), [*self.slot.values(), self._new()]))

    def predict(self, step, l, i0, i1):
        """Returns pred, mask for octs i0 <= i < i1 on level l+1. mask None: all cells have a prediction"""
        tree, slot = self.tree, self.slot
        if step.rule == 'sons':
            return predict.mean_of_sons(tree.son, slot[step.slot], i0, i1)
        if step.rule == 'velocity':
            return predict.velocity_of_sons(tree.son, slot['rho'], slot[step.slot], i0, i1)
        if step.rule == 'left':
            return predict.left_face_of_sons(tree.son, slot[step.slot], step.dim, i0, i1)
        if step.rule == 'right':
            return predict.left_face_of_neighbour(tree.nbor, slot['a'], step.dim, i0, i1)
        if step.rule == 'pressure':                         # proportional to the density in isothermal runs
            return self.pressure_factor * slot['rho'][i0:i1].astype('f8'), None
        if step.rule == 'acceleration':
            return predict.acceleration(tree.key, tree.father, tree.nbor, slot['phi'], slot['f0'], slot['f1'],
                                        slot['f2'], l, step.dim, i0, i1)
        raise ValueError(step.rule)

    def at_particles(self, what, a, b, boxlen, position):
        """Interpolate from slots a and b to the particles. what: VALUE, PRODUCT or MEAN. position: (3, n)"""
        return predict.at_particles(self.tree.son, self.tree.nlevel, boxlen, position, what, self.slot[a], self.slot[b])


def owned_mask(numbl, r):
    """For each oct in the files of rank r+1: is it owned by the rank?"""
    owner = np.tile(np.arange(numbl.shape[1]), numbl.shape[0])
    return np.repeat(owner == r, numbl.ravel())


def first_of_owner(tree, numbl):
    """For each oct in the files of a rank: the first oct of the same owner and level"""
    return np.repeat(tree.start[:, :-1].ravel(), numbl.ravel())
