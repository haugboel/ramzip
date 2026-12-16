"""Compress a RAMSES output into one ramzip'ed file.

Before the file gets its final name it is tested twice:
  - The result is restored in memory and compared with every byte of the original. If the options ask for single
    precision, it is compared with the original after rounding. For particles = cell each position is checked.
  - With option validate it is also uncompressed to files, e.g. in /dev/shm, and these are compared with the original
    to measure the difference in each variable. See validate.py.
The results are added to ramzip.log in the folder of the compressed file. The original is never changed. It is only
removed if that is asked for, see remove.py.
"""
import os
import tempfile
import time
from collections import namedtuple

from ramzip import validate
from ramzip.core.container import Reader
from ramzip.core.errors import RamzipError
from ramzip.core.restore import restore
from ramzip.core.output_io import OutputChecker
from ramzip.core.store import store
from ramzip.remove import Source
from ramzip.uncompress import uncompress

LOG = 'ramzip.log'
Result = namedtuple('Result', 'original size lines')                # sizes in bytes, and the report


def _size_table(out):
    """Size of each variable, the particles, and the rest"""
    table = {}
    for name, size in out.sizes().items():
        if name.startswith('part'):
            name = 'particles'
        elif not name.startswith(('hydro', 'grav')):
            name = 'octree and headers'
        table[name] = table.get(name, 0) + size
    return [f'  {name:20s}{table[name] / 1e6:12.1f} MB' for name in sorted(table)]


def _verify(output, filename, out, options, pool, log):
    """Restore the compressed file in memory, and compare. Returns (lines for the log file, list of errors)"""
    log('verifying: restoring the compressed file in memory and comparing with the original')
    meta = out.meta
    original = OutputChecker(output, meta)
    restore(Reader(filename), original, pool, meta['dtype'].get('part', 'f8'), lambda text: None)
    rounded = ' after rounding' if meta['source_type'] != meta['dtype'] else ''
    lines = [f'verified in memory: everything stored is identical to the original{rounded}']
    if options['particles'] == 'cell' and 'part' in meta['stems']:
        lines.append(f'verified in memory: the same particles in the same cells, positions differ by at most '
                     f'2^-{int(options["offset_bits"]) + 1} cells')
    if not options['validate']:
        lines += [f'{what} derived: rms difference / rms = {(diff2 / max(sum2, 1e-300))**0.5:.2e}'
                  for what, (diff2, sum2) in sorted(original.derived.items())]
    return lines, original.errors


def _validate(output, filename, options, pool, log):
    """Uncompress to a temporary folder and compare the files with the original. Returns the same as _verify"""
    folder = options['validate_folder']
    if not os.path.isdir(folder):
        raise RamzipError(f'validate_folder {folder} does not exist')
    with tempfile.TemporaryDirectory(dir=folder, prefix='ramzip_') as tmp:
        log(f'validating: uncompressing to {tmp}')
        try:
            uncompress(filename, tmp, options['particle_files'], pool, lambda text: None)
        except RamzipError as error:
            raise RamzipError(f'validation: {error}. Another folder: -validate-folder. Without: -no-validate') from None
        log('validating: comparing the files with the original')
        rows, errors, nfile, same = validate.compare(output, tmp, pool)
    lines = [f'validated in {folder}: {same} of {nfile} files are bitwise identical'] + validate.table(rows)
    return lines, errors + validate.check(rows, options)


def compress_output(output, filename, options, pool, log, remove=False):
    """Compress, test, remove the source files if remove is set, and add the result to the log file. The compressed file
    only gets its name if all is well. An existing file is then replaced. Returns a Result, or raises an exception"""
    begin = time.time()
    lines, errors, temporary = [], [], filename + '.incomplete'
    source = Source(output) if remove else None
    try:
        out = store(output, filename, options, pool, log)
        lines, errors = _verify(output, temporary, out, options, pool, log)
        if options['validate'] and not errors:
            found, errors = _validate(output, temporary, options, pool, log)
            lines += found
        if errors:
            errors = errors[:20] + [f'{len(errors)} differences. The result is left in {temporary}']
            raise RamzipError('\n'.join(errors))
        original, size = out.meta['original_size'], os.path.getsize(temporary)
        out.commit()
        result = f'{original / 1e6:.1f} MB -> {size / 1e6:.1f} MB, ratio {original / size:.2f}'
        log(f'done: {result}')
        if remove:
            lines += source.remove(out.meta['sizes'])
    except BaseException as error:
        if not errors and os.path.exists(temporary):            # with errors it is kept, to find out why
            os.remove(temporary)
        result = f'FAILED: {error or type(error).__name__}'
        raise
    finally:
        choices = ', '.join(f'{k} = {options[k]}' for k in ('grid', 'gravity', 'particles', 'offset_bits'))
        with open(os.path.join(os.path.dirname(os.path.abspath(filename)), LOG), 'a') as f:
            print(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {os.path.abspath(output)} -> {filename}',
                  f'options: {choices}', f'{result}, {time.time() - begin:.0f} s', *lines, '', sep='\n', file=f)
    return Result(original, size, _size_table(out) + lines)


def zip_output(output, target, options, pool, log):
    """The command for one output. target: name of the compressed file, a folder for it, or None for the current
    folder. Returns (name of the compressed file, Result)"""
    filename = os.path.basename(os.path.abspath(output)) + '.ramz'
    if target:
        filename = os.path.join(target, filename) if os.path.isdir(target) else target
    if not os.path.isdir(output):
        raise RamzipError(f'There is no folder {output}')
    if os.path.realpath(os.path.dirname(os.path.abspath(filename))) == os.path.realpath(output):
        raise RamzipError('The compressed file must not be in the folder of the output')
    if os.path.lexists(filename) and not options['force']:
        raise RamzipError(f'{filename} exists already. Use -force to replace it')
    return filename, compress_output(output, filename, options, pool, log, options['remove_source_files'])
