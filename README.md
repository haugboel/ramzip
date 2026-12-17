ramzip
======

Compressed storage of data from the adaptive mesh refinement code
RAMSES (https://github.com/ramses-organisation/ramses).

Current tool is adapted for the specific output format used in the Copenhagen
version of RAMSES, but can easily be adapted for other versions on request.

`ramzip` stores a complete output in one file that is typically 3 times
smaller, or 5 to 10 times with `-lossy`. `ramunzip` restores the original
files, either bitwise identical or with reduced precision when using lossy
compression. Cells, cubes and particles can also be read directly from the
ramzip'ed file in Python, and only the parts that are needed are read.

The size of one output from a starformation run with tracer particles, on
72 ranks and with levels 8 to 14, made by RAMSES in double precision:

    original files              12416 MB
    ramzip                       3630 MB     3.4 times smaller, lossless
    ramzip -lossy                1474 MB     8.4 times smaller, see below

Status: version 1.0, first release.

Installation
------------

Needs Python 3.10 or newer with numpy, numba and zstandard.

    pip install .

Or without installation: put the folder `bin` of this repository in your
`PATH`. The commands there use the `python3` in your `PATH`.


Use
---

Compress an output to output_00168.ramz in the current folder. It is bitwise
identical when it is restored:

    ramzip output_00168

The same, but smaller and with less precision:

    ramzip -lossy output_00168

Compress all outputs of a run, and copy the other files that are needed to
continue it:

    ramzip -run data /archive/data

Restore the folder output_00168:

    ramunzip output_00168.ramz

Only describe the ramzip'ed file and the run:

    ramunzip -info output_00168.ramz

Only restore the small files, such as info, header and stars:

    ramunzip -headers output_00168.ramz

`ramzip -h` and `ramunzip -h` show all options. The default values are in an
options file. To change them, make a copy, edit it, and use that:

    ramzip -write-options options.ini
    ramzip -o options.ini output_00168


Use in Python
-------------

The functions `zip` and `unzip` have the same options as the commands:

    import ramzip as rz

    rz.zip('output_00168')
    rz.unzip('output_00168.ramz', 'restored')
    print(rz.info('output_00168.ramz'))

Read data directly from the ramzip'ed file. The box has size 1 and is
periodic:

    # leaf cells in a region with centre r and size dr
    cells = rz.cell('output_00168.ramz', r=[0.5, 0.5, 0.5],
                    dr=[0.1, 0.1, 0.1], lmax=14)

    # density on a uniform grid of 256^3 cells, for output 168 in a folder
    cube, offset = rz.cube(168, datadir='/archive/data', lmax=8, type=1)

    # all particles
    particles = rz.particle('output_00168.ramz')


Lossy compression
-----------------

With `-lossy`:

- The grid is stored in single precision.
- Tracer particles are stored as the cell they are in, and a 24-bit offset
  inside it. Their velocity and hydro variables are interpolated from the grid
  when they are restored, and the particles of a rank are restored in a
  different order.

The headers, with for example the time, keep their full precision. By default
ramunzip restores the files in the precision of the original output; choose
another with `ramunzip -single` or `ramunzip -double`.

RAMSES can still continue a run from the restored files. To keep every bit of
some outputs in a full run, add `-lossless-every 10` or
`-lossless-outputs 57,436`.


Tests of every file
-------------------

A ramzip'ed file is only given its final name after passing two validation tests

1. It is restored in memory and compared with every byte of the original,
   after rounding if `-lossy` is used.
2. It is decompressed to files, and these are compared with the original. This
   is done in /dev/shm, which needs room for a complete output. Choose
   another folder with `-validate-folder`, or skip this test with
   `-no-validate`.

The differences in each variable are written to ramzip.log, next to the
ramzip'ed file.


Removing the original
---------------------

With `-remove-source-files` the files of an output are removed after both
tests. With `-lossy` the original can then NOT be restored bitwise identical.

Files that are not stored in the ramzip'ed file are kept. In a full run the
last output is kept if it is less than 24 hours old, or always with
`-keep-last`.


Known Limits
------------

- MHD, three dimensions, a periodic box with one root cell, Hilbert ordering,
  and at most 43 levels.
- No star or sink particles in the particle files. Sinks in stars_output.dat
  are fine.
- Not tested on runs made in single precision.


Author, citation and licence
----------------------------

Troels Haugbølle, Niels Bohr Institute, University of Copenhagen
haugboel@nbi.ku.dk
https://orcid.org/0000-0002-9422-8684
doi: 10.5281/zenodo.25298138

If you use ramzip for a publication, please cite it, see CITATION.cff.

The functions to read cells, cubes and particles are inspired by the Fortran
amr2XXX utilities in RAMSES and by pyramses originally created by Søren
Frimann.

Claude was used to assist in the development of this utility.

DISCLAIMER: While ramzip has been extensively tested, no guarantees are
made regarding its correctness, reliability, or fitness for any particular
purpose. Use it at your own risk. This is in addition to what is written
in the license.

IMPORTANT: Before deleting your original RAMSES outputs, ALWAYS verify
that the compressed files decompress correctly and reproduce the original
data exactly (or approximately with lossy compression), and that you can restart
your runs if needed. The authors are not responsible for data loss.

License: CeCILL 2.1, see LICENSE. It is in the same family as the licence of
RAMSES, and compatible with the GNU GPL.
