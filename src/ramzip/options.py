"""The options of ramzip and ramunzip. The commands, the Python functions and the options file all follow from OPTIONS.

Options with a section are in the options file. A file must have all of them, and nothing else: there are no default
values in the code, only in the installed options.ini. What is given on the command line or in Python goes first."""
import configparser
import os
from collections import namedtuple

from ramzip.core.errors import RamzipError

DEFAULT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'options.ini')


# Functions that convert the text of an option to its value, or raise a ValueError

def integer(low, high):
    def convert(text):
        if not low <= int(text) <= high:
            raise ValueError(f'must be from {low} to {high}')
        return int(text)
    return convert


def choice(*names):
    def convert(text):
        if text not in names:
            raise ValueError(f'must be one of: {", ".join(names)}')
        return text
    convert.names = names                           # for the help text
    return convert


def switch(text):
    if text.lower() not in ('yes', 'no', 'true', 'false'):
        raise ValueError('must be yes or no')
    return text.lower() in ('yes', 'true')


def text(value):
    """Any text, for example the name of a file"""
    return value


def numbers(value):
    """'57,436', or a list of numbers in Python"""
    return sorted({int(n) for n in value.strip('[](){}').replace(',', ' ').split()})


# command: 'zip', 'unzip' or both. section: in the options file, or None
Option = namedtuple('Option', 'name command section convert help')
OPTIONS = [
    Option('lossless', 'zip', None, switch,
           'the restored files are bitwise identical to the original: grid = native, gravity = full, '
           'particles = native. This is the default, unless the options file says otherwise'),
    Option('lossy', 'zip', None, switch,
           'smaller files: grid = single, particles = cell. Tracer particles get interpolated velocities'),
    Option('run', 'zip', None, switch,
           'compress all outputs of a run. The source is the folder with output_NNNNN, the target is a folder too. '
           'Copies the other files that are needed to continue the run'),
    Option('lossless_every', 'zip', None, integer(1, 99999),
           'with run and lossy: outputs with a number that is a multiple of this are lossless'),
    Option('lossless_outputs', 'zip', None, numbers,
           'with run and lossy: outputs with these numbers are lossless, e.g. 57,436'),
    Option('keep_last', 'zip', None, switch,
           'with run and remove_source_files: keep the last output. Default: yes if it is less than 24 hours old'),
    Option('single', 'unzip', None, switch,
           'restore all files in single precision. Default: the precision of the original output'),
    Option('double', 'unzip', None, switch,
           'restore all files in double precision. Default: the precision of the original output'),
    Option('headers', 'unzip', None, switch,
           'only the small files that do not belong to a rank: info, header, stars'),
    Option('remove_source_files', 'zip unzip', None, switch,
           'after all tests, remove the files that were compressed, or the compressed file that was restored'),
    Option('force', 'zip unzip', None, switch, 'overwrite existing files'),
    Option('info', 'unzip', None, switch, 'describe the compressed file and the run, and write nothing'),
    Option('write_options', 'zip', None, text,
           'write a copy of the installed options file, to edit, and do nothing else'),
    Option('quiet', 'zip unzip', None, switch, 'only print errors'),
    Option('options', 'zip unzip', None, text, 'options file to use instead of the installed one'),
    Option('threads', 'zip unzip', 'run', integer(1, 1024), 'number of threads'),
    Option('grid', 'zip', 'compress', choice('native', 'single'), 'precision of the amr, hydro and grav files'),
    Option('gravity', 'zip', 'compress', choice('full', 'potential'),
           'store potential and acceleration, or only the potential'),
    Option('particles', 'zip', 'compress', choice('cell', 'native', 'single'),
           'store the cell and an offset in it, or all records'),
    Option('offset_bits', 'zip', 'compress', choice('16', '24'), 'bits of the offset for particles = cell'),
    Option('zstd_level', 'zip', 'compress', integer(1, 22), 'effort of the compression'),
    Option('validate', 'zip', 'compress', switch, 'uncompress to files, and compare these with the original'),
    Option('validate_folder', 'zip', 'compress', text, 'where to uncompress for validate. /dev/shm is in memory'),
]
IN_FILE = {(o.section, o.name): o for o in OPTIONS if o.section}
LOSSLESS = {'grid': 'native', 'gravity': 'full', 'particles': 'native'}
LOSSY = {'grid': 'single', 'particles': 'cell'}


def of_command(command):
    return {o.name: o for o in OPTIONS if command in o.command.split()}


def read_options_file(filename):
    """Returns a dictionary {option: value}. Any missing, unknown or invalid option is an error"""
    parser = configparser.ConfigParser(inline_comment_prefixes=('#',), interpolation=None)
    with open(filename) as f:
        parser.read_file(f)
    found = {(section, name) for section in parser.sections() for name in parser[section]}
    errors = [f'missing option {name} in [{section}]' for section, name in sorted(set(IN_FILE) - found)]
    errors += [f'unknown option {name} in [{section}]' for section, name in sorted(found - set(IN_FILE))]
    options = {}
    for section, name in sorted(set(IN_FILE) & found):
        try:
            options[name] = IN_FILE[section, name].convert(parser[section][name])
        except ValueError as error:
            errors.append(f'{name} in [{section}]: {error}')
    if errors:
        raise RamzipError('\n'.join(f'{filename}: {e}' for e in errors))
    return options


def get_options(command, given):
    """All options for a command. given: {name: value} from the command line (text) or Python. None means not given"""
    known = of_command(command)
    given = {name: value for name, value in given.items() if value is not None}
    unknown = sorted(set(given) - set(known))
    if unknown:
        raise TypeError(f'unknown option: {", ".join(unknown)}')
    for name in given:
        try:
            given[name] = known[name].convert(str(given[name]))
        except ValueError as error:
            raise RamzipError(f'option {name}: {error}') from None
    if given.get('lossless'):
        wrong = [f'{name} = {given[name]}' for name, value in LOSSLESS.items() if given.get(name, value) != value]
        if wrong or given.get('lossy'):
            raise RamzipError(f'lossless is not possible with {", ".join(wrong) or "lossy"}')
    return {**dict.fromkeys(known), **read_options_file(given.get('options', DEFAULT_FILE)),
            **(LOSSY if given.get('lossy') else {}), **(LOSSLESS if given.get('lossless') else {}), **given}
