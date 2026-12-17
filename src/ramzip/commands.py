"""The commands ramzip and ramunzip. All options come from the table in options.py"""
import argparse
import signal
import sys

from ramzip import api
from ramzip.core.errors import RamzipError
from ramzip.options import of_command, switch
from ramzip.version import AUTHOR, CITATION, __version__

SHORT = {'options': '-o', 'force': '-f', 'quiet': '-q'}
# Problems with the input, and not in this program. Everything else is shown with a traceback
EXPECTED = RamzipError, OSError, ValueError, NotImplementedError, OverflowError

ZIP_TEXT = """Compress RAMSES outputs. Operate on a single output or all outputs of a run.

  ramzip output_00168                       to output_00168.ramz in the current folder
  ramzip output_00168 /archive              to another folder, or give the name of the file
  ramzip -lossy output_00168                smaller, in single precision
  ramzip -run data /archive/data            a full run, and the other files that are needed to continue it
  ramzip -write-options options.ini         write an options file to edit. Use it with -o options.ini

The result is tested before the compressed file gets its name. Details are added to ramzip.log in its folder."""
UNZIP_TEXT = """Restore a RAMSES output from a ramzip'ed file.

  ramunzip output_00168.ramz                to output_00168 in the current folder
  ramunzip output_00168.ramz /scratch/test  to another folder, which gets the files
  ramunzip -single output_00168.ramz        all files in single precision, instead of that of the original
  ramunzip -info output_00168.ramz          only describe the ramzip'ed file"""


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Shows one spelling of each option"""

    def _format_action_invocation(self, action):
        if not action.option_strings:
            return super()._format_action_invocation(action)
        names = [name for name in action.option_strings if len(name) == 2][:1]
        names += [name for name in action.option_strings if len(name) > 2][:1]
        return ', '.join(names) + (f' {action.metavar}' if action.nargs != 0 and action.metavar else '')


def spellings(name):
    """-validate-folder, -validate_folder, --validate-folder, --validate_folder"""
    return list(dict.fromkeys(dash + text for dash in ('-', '--') for text in (name.replace('_', '-'), name)))


def make_parser(command):
    parser = argparse.ArgumentParser(
        prog=f'ram{command}', description=ZIP_TEXT if command == 'zip' else UNZIP_TEXT, allow_abbrev=False,
        usage=f'ram{command} [options] source [target]', formatter_class=HelpFormatter,
        epilog='Options can have one or two dashes. An option that is not given has its value from the options file.')
    parser.add_argument('source', nargs='?',
                        help='folder of the output or run' if command == 'zip' else "ramzip'ed file")
    parser.add_argument('target', nargs='?', help='what to create')
    for option in of_command(command).values():
        names = ([SHORT[option.name]] if option.name in SHORT else []) + spellings(option.name)
        if option.convert is switch:
            parser.add_argument(*names, dest=option.name, action='store_const', const='yes', help=option.help)
            if option.section or option.name == 'keep_last':        # can be on without being given
                parser.add_argument(*spellings('no_' + option.name), dest=option.name, action='store_const', const='no',
                                    help=f'the opposite of -{option.name.replace("_", "-")}')
        else:
            values = '|'.join(getattr(option.convert, 'names', 'x'))
            parser.add_argument(*names, dest=option.name, metavar=values, help=option.help)
    parser.add_argument('-version', '--version', action='version', help='show the version, author and how to cite',
                        version=f'ramzip {__version__}\n{AUTHOR}\n{CITATION}')
    return parser


def stop(number, frame):
    """Let the program remove its temporary files when it is stopped"""
    sys.exit(f'stopped by signal {number}')


def run(command, arguments):
    parser = make_parser(command)
    given = vars(parser.parse_intermixed_args(arguments))
    source, target = given.pop('source'), given.pop('target')
    if source is None and not given.get('write_options'):
        parser.error('no source given. See -h')
    for number in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(number) == signal.SIG_DFL:              # not if started with nohup
            signal.signal(number, stop)
    try:
        result = getattr(api, command)(source, target, **given)
        if given.get('info'):
            print(result)
    except EXPECTED as error:
        sys.exit(f'ram{command}: {error}' if isinstance(error, (RamzipError, OSError)) else
                 f'ram{command}: {type(error).__name__}: {error}')
    except KeyboardInterrupt:
        sys.exit(f'ram{command}: interrupted')


def ramzip():
    run('zip', sys.argv[1:])


def ramunzip():
    run('unzip', sys.argv[1:])
