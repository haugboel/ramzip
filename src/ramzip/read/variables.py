"""The variables for cubes, with the same numbers as in amr2cube."""
import numpy as np

from ramzip.read.files import read_info

SCALE_T2 = 1.2027236e-8                         # from P/rho to T/mu, see amr2cube

# type in amr2cube: numbers of the variables (from 0)
CUBE_VARIABLES = {-2: (), 0: (), -1: (0,), -5: (4, 7), -6: (5, 8), -7: (6, 9), -11: (0, 10), -12: (1, 2, 3),
                  -13: tuple(range(4, 10)), -14: (0, 10), -15: tuple(range(11)), -16: tuple(range(4, 10))}


def needed_variables(type):
    """Returns hydro or grav, and the variables"""
    if type in CUBE_VARIABLES:
        return 'hydro', CUBE_VARIABLES[type]
    if type == 104:
        return 'grav', (3,)
    if 1 <= type <= 99:
        return 'hydro', (type - 1,) if type < 12 else (0, type - 1)
    raise NotImplementedError(f"Type {type} can not be read from a ramzip'ed file. Use ramunzip")


def cell_value(type, v, dx, rank, level, reader):
    """The same as 'Extract variable' in amr2cube. v: the needed variables"""
    if type == 0:
        return level
    if type == -2:
        return rank
    if type == -1:
        return np.log10(v[0])
    if type in (-5, -6, -7):
        return 0.5 * (v[-type - 1] + v[2 - type])
    if 12 <= type <= 99:
        return np.log(v[type - 1] / v[0])
    if type == -11:
        info = read_info(reader)
        return SCALE_T2 * (float(info['unit_l']) / float(info['unit_t']))**2 * v[10] / v[0]
    if type == -12:
        return np.sqrt(v[1]**2 + v[2]**2 + v[3]**2)
    if type == -16:
        return (v[7] - v[4] + v[8] - v[5] + v[9] - v[6]) / dx           # in this order for the same round-off
    if type == 104:
        return v[3]
    if 1 <= type <= 11:
        return v[type - 1]
    if type != -14:
        b = [0.5 * (v[4 + d] + v[7 + d]) for d in range(3)]
    if type == -13:
        return np.sqrt(b[0]**2 + b[1]**2 + b[2]**2)
    head = reader.array('head.hydro', 1, dtype='i4')                    # gamma is the last header record
    gamma = float(head[-1 - head[-1] // 4:-1].view(f'f{head[-1]}')[0])
    sound = gamma * v[10] / v[0]
    if type == -14:
        return np.sqrt(sound)
    half = 0.5 * ((b[0]**2 + b[1]**2 + b[2]**2) / v[0] + sound)         # type -15: speed in the Courant condition
    return sum(np.abs(v[1 + d]) + np.sqrt(half + np.sqrt(half**2 - sound * b[d]**2 / v[0])) for d in range(3))
