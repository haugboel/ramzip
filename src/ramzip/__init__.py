"""Compressed storage of RAMSES outputs.

  import ramzip as rz

  rz.zip('output_00168')                    compress an output to output_00168.ramz
  rz.zip('output_00168', lossy=True)        smaller, in single precision
  rz.unzip('output_00168.ramz')             restore it
  rz.info('output_00168.ramz')              describe it
  rz.cell, rz.cube, rz.particle             read data directly from the ramzip'ed file

See help(rz.zip) etc. for the options."""
from ramzip.api import info, unzip, zip
from ramzip.core.errors import RamzipError
from ramzip.read.cells import cell
from ramzip.read.cubes import cube
from ramzip.read.particles import particle
from ramzip.version import __version__

__all__ = []                                    # zip is also a Python function, so "from ramzip import *" gives nothing
