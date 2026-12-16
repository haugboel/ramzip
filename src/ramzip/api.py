"""The functions zip, unzip and info. The commands ramzip and ramunzip call them with the same options."""
import inspect
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

from ramzip import remove
from ramzip.compress import zip_output
from ramzip.core.errors import RamzipError
from ramzip.describe import describe
from ramzip.full_run import zip_run
from ramzip.options import DEFAULT_FILE, get_options, of_command
from ramzip.read.names import compressed_file
from ramzip.uncompress import unzip_output


def _with_options(command):
    """Decorator: adds the options of a command to the help text and the signature of a function"""
    def decorate(function):
        options = of_command(command).values()
        function.__doc__ += '\n\nOptions, see the options file for more:\n' + '\n'.join(
            f'  {o.name:20} {o.help}' for o in options)
        parameters = list(inspect.signature(function).parameters.values())[:-1]
        parameters += [inspect.Parameter(o.name, inspect.Parameter.KEYWORD_ONLY, default=None) for o in options]
        function.__signature__ = inspect.Signature(parameters)
        return function
    return decorate


def _progress(quiet):
    begin = time.time()

    def log(text):
        if not quiet:
            print(f'{time.time() - begin:8.1f} s  {text}', flush=True)
    return log


@_with_options('zip')
def zip(source=None, target=None, **given):
    """Compress an output, or a full run with run=True. The same as the command ramzip.

source: folder of the output, or with run=True the folder with all outputs
target: compressed file, or a folder for it. Default: output_NNNNN.ramz in the current folder
Returns the name of the compressed file, or of the folder for a full run."""
    options = get_options('zip', given)
    if options['write_options']:
        if os.path.lexists(options['write_options']) and not options['force']:
            raise RamzipError(f'{options["write_options"]} exists already')
        shutil.copyfile(DEFAULT_FILE, options['write_options'])
        return options['write_options']
    if source is None:
        raise RamzipError('Which output?')
    for name in ('lossless_every', 'lossless_outputs', 'keep_last'):
        if options[name] is not None and not options['run']:
            raise RamzipError(f'{name} is only for a full run')
    if options['keep_last'] is not None and not options['remove_source_files']:
        raise RamzipError('keep_last is only for remove_source_files')
    remove.check_options(options)
    source, log = os.path.expanduser(source), _progress(options['quiet'])
    target = target and os.path.expanduser(target)
    with ThreadPoolExecutor(options['threads']) as pool:
        if options['run']:
            zip_run(source, target, options, pool, log)
            return target
        filename, result = zip_output(source, target, options, pool, log)
    if not options['quiet']:
        print(*result.lines, sep='\n')
    return filename


@_with_options('unzip')
def unzip(source, target=None, **given):
    """Restore an output from a ramzip'ed file. The same as the command ramunzip.

source: ramzip'ed file
target: folder for the files of the output. Default: output_NNNNN in the current folder
Returns the name of the folder, or with info=True a description of the compressed file."""
    options = get_options('unzip', given)
    if options['info']:
        if options['remove_source_files']:
            raise RamzipError('remove_source_files is not possible with info')
        return info(source)
    with ThreadPoolExecutor(options['threads']) as pool:
        return unzip_output(compressed_file(source), target and os.path.expanduser(target), options, pool,
                              _progress(options['quiet']))


def info(source, datadir='.'):
    """Describe a ramzip'ed file, and the run it comes from. Returns a dictionary. Printing it gives a table.

    source: compressed file, or number of the output in folder datadir"""
    return describe(compressed_file(source, datadir))
