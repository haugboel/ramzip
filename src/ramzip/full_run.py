"""Compress all outputs of a run, and copy the other files that are needed to continue it, see run_files.py.

Each output_NNNNN in the source folder becomes output_NNNNN.ramz in the target folder, which can be the same folder.
If an output fails the rest is still done. The command can be repeated if it was interrupted, or if the run has made
more outputs: those that have a compressed file already are skipped, unless option force is given."""
import os
import re
import time

from ramzip.compress import LOG, compress_output
from ramzip.core.errors import RamzipError
from ramzip.options import LOSSLESS
from ramzip.remove import keep_output
from ramzip.run_files import OUTPUT, copy_run_files


def _is_output(folder):
    """False if there are only leftover files, for example because the output itself was compressed and removed"""
    return any(re.fullmatch(r'amr_\d{5}\.out00001', name) for name in os.listdir(folder))


def _options_for(number, options):
    """The options for one output"""
    every, numbers = options['lossless_every'], options['lossless_outputs'] or ()
    return {**options, **LOSSLESS} if number in numbers or every and number % every == 0 else options


def _check_removal(outputs, folder, done, options):
    """For remove_source_files. Returns the name of the last output if that is kept, or None"""
    links = [name for name in outputs if os.path.islink(folder[name])]
    if links:
        raise RamzipError(f'remove_source_files is not possible: these folders are links: {" ".join(links)}')
    last = outputs[-1] if outputs else None
    kept = last if last and keep_output(folder[last], options['keep_last']) else None
    both = [name for name in outputs if name in done and name != kept]
    if both and not options['force']:
        raise RamzipError(f'{len(both)} outputs have a compressed file already: {" ".join(both[:10])}. '
                          f'Use -force to compress them again and then remove the source files')
    return kept


def zip_run(source, target, options, pool, log):
    """Raises a RamzipError at the end if anything failed"""
    if target is None:
        raise RamzipError('A full run needs two folders: one with the outputs, and one for the compressed files')
    if not os.path.isdir(source):
        raise RamzipError(f'There is no folder {source}')
    if os.path.realpath(target).startswith(os.path.realpath(source) + os.sep):
        raise RamzipError('The target folder must not be inside the source folder')

    folder = {name: os.path.join(source, name) for name in sorted(os.listdir(source)) if re.fullmatch(OUTPUT, name)}
    if not folder:
        raise RamzipError(f'No outputs in {source}')
    compressed = {name: os.path.join(target, name + '.ramz') for name in folder}
    outputs = [name for name in folder if _is_output(folder[name])]
    done = {name for name in folder if os.path.exists(compressed[name])}
    for number in options['lossless_outputs'] or ():
        name = f'output_{number:05d}'
        if name not in folder and not os.path.exists(os.path.join(target, name + '.ramz')):
            raise RamzipError(f'lossless_outputs: there is no output {number}')
    remove, kept = options['remove_source_files'], None
    if remove:
        kept = _check_removal(outputs, folder, done, options)
        if kept:
            log(f'{kept}: the last output, the source files will be kept')
    os.makedirs(target, exist_ok=True)

    failed, skipped, original, size = [], 0, 0, 0
    for name in folder:
        if name not in outputs and name in done:
            skipped += 1
            log(f'{name}: skipped. Compressed file exists')
            continue
        if name in done and not options['force']:
            skipped += 1
            continue
        begin, chosen = time.time(), _options_for(int(name[-5:]), options)
        kind = 'lossless' if chosen.items() >= LOSSLESS.items() else 'lossy'
        try:
            result = compress_output(folder[name], compressed[name], chosen, pool, lambda text: None,
                                       remove and name != kept)
        except Exception as error:                                  # go on with the next output
            failed.append(name)
            log(f'{name}: FAILED: {error}')
            continue
        original, size = original + result.original, size + result.size
        log(f'{name}: {kind}, {result.original / 1e6:.0f} -> {result.size / 1e6:.0f} MB, '
            f'ratio {result.original / result.size:.2f}, {time.time() - begin:.0f} s')
    log(f'{len(folder) - skipped - len(failed)} compressed, {skipped} skipped (done before), {len(failed)} failed')
    if size:
        log(f'{original / 1e9:.1f} -> {size / 1e9:.1f} GB, ratio {original / size:.2f}')

    lines, errors = copy_run_files(source, target)
    for line in lines:
        log(line)
    with open(os.path.join(target, LOG), 'a') as f:
        print(f'{time.strftime("%Y-%m-%d %H:%M:%S")}  {os.path.abspath(source)}', *lines, '', sep='\n', file=f)
    if failed or errors:
        raise RamzipError(f'{len(failed)} outputs and {errors} other files failed: {" ".join(failed[:10])}. See '
                          f'{os.path.join(target, LOG)}')
