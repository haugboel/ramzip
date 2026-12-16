"""Find a ramzip'ed file."""
import os
from numbers import Integral


def compressed_file(source, datadir='.'):
    """source: name of the file, or the number of the output in folder datadir"""
    if isinstance(source, Integral):
        source = os.path.join(datadir, f'output_{source:05d}.ramz')
    filename = os.path.expanduser(os.fspath(source))
    if not os.path.isfile(filename):
        raise FileNotFoundError(f"There is no ramzip'ed file {filename}")
    return filename
