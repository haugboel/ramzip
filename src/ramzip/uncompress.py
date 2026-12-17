"""Restore a RAMSES output from a ramzip'ed file.

By default the files have the precision of the original, also if the data are stored in single precision. The headers
are then identical to the original, which keeps for example the time in double precision. With precision single or
double all files are written in that precision instead.

The checksum of every file is compared with that of the original (after rounding the data, if the compressed file has
them in single precision). This is not possible for grav files if only the potential is stored, for particle files if
particles = cell, and for files that are written in another precision than the original.
"""
import os
import re
import shutil

from ramzip.core.container import Reader
from ramzip.core.errors import RamzipError
from ramzip.core.restore import output_types, restore
from ramzip.core.output_io import OutputWriter, checksum


def _prepare(path, names, force):
    """Make folder path. With force, files with the given names are removed first, and all other files are kept.
    Removing instead of overwriting them makes sure that nothing is written through a link to another file"""
    os.makedirs(path, exist_ok=True)
    existing = [os.path.join(path, name) for name in names if os.path.lexists(os.path.join(path, name))]
    if existing and not force:
        raise RamzipError(f'{len(existing)} files exist already, for example {existing[0]}. '
                          f'Use -force to overwrite them')
    for name in existing:
        os.remove(name)


def uncompress(filename, path, precision, pool, log, force=False):
    """Restore an output in folder path, which must be empty or new, unless force is set.
    precision: native (as the original), single or double"""
    reader = Reader(filename)
    meta = reader.meta
    os.makedirs(path, exist_ok=True)
    if os.listdir(path) and not force:
        raise RamzipError(f'{path} is not empty. Use -force to overwrite the files of this output')
    sizes, expected = dict(meta['sizes']), dict(meta['checksums'])
    for kind, dtype in output_types(meta, precision).items():
        if dtype != meta['source_type'][kind]:
            for name in [n for n in sizes if n.startswith(meta['stems'][kind])]:
                sizes[name] *= 2 if dtype == 'f8' else 1        # upper limit
                expected.pop(name, None)
    replaced = sum(os.lstat(os.path.join(path, n)).st_size for n in sizes if os.path.lexists(os.path.join(path, n)))
    if shutil.disk_usage(path).free + replaced < sum(sizes.values()):
        raise RamzipError(f'Not enough space for {path}: {sum(sizes.values()) / 1e9:.1f} GB')

    _prepare(path, sizes, force)
    restore(reader, OutputWriter(path), pool, precision, log)
    log('checksums')
    found = pool.map(lambda name: checksum(os.path.join(path, name)), expected)
    bad = [name for name, x in zip(expected, found) if x != expected[name]]
    if bad:
        raise RamzipError(f'FAILED: {len(bad)} files have a wrong checksum: {" ".join(bad[:10])}')
    rounded = ' after rounding' if meta['source_type'] != meta['dtype'] else ''
    log(f'done: {len(sizes)} files. {len(expected)} have the same checksum as the original{rounded}')
    if len(expected) < len(sizes):
        log(f'{len(sizes) - len(expected)} files have no checksum: derived acceleration, particles in another order, '
            f'or another precision than the original')


def _uncompress_headers(filename, path, force):
    """Restore only the files that do not belong to a rank. Returns their names"""
    reader = Reader(filename)
    names = reader.meta['other']
    _prepare(path, names, force)
    for i, name in enumerate(names):
        with open(os.path.join(path, name), 'wb') as f:
            f.write(reader.array('other', i).tobytes())
        if checksum(os.path.join(path, name)) != reader.meta['checksums'][name]:
            raise RamzipError(f'FAILED: {name} has a wrong checksum')
    return names


def _flush(path):
    """Wait until the files in a folder are on disk"""
    for name in os.listdir(path):
        fd = os.open(os.path.join(path, name), os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)


def unzip_output(filename, path, options, pool, log):
    """The command, except for -info. Returns the folder with the output"""
    remove = options['remove_source_files']
    if options['headers'] and remove:
        raise RamzipError('remove_source_files is not possible with headers')
    if path is None:
        number = re.search(r'\d{5}', Reader(filename).meta['stems']['amr'])[0]
        path = f'output_{number}'
        log(f'writing to {path}')
    if options['headers']:
        log('restored ' + ' '.join(_uncompress_headers(filename, path, options['force'])))
        return path
    if options['single'] and options['double']:
        raise RamzipError('single and double are not possible together')
    precision = 'single' if options['single'] else 'double' if options['double'] else 'native'
    uncompress(filename, path, precision, pool, log, options['force'])
    if remove:
        _flush(path)
        os.remove(filename)
        log(f'removed {filename}')
    return path
