"""Remove the files of an output after it was compressed. All rules for -remove-source-files are here.

  1. Only after the compressed file passed all tests, has its final name, and is on disk. Option validate must be on.
  2. Only files that are stored in the compressed file. All others are kept, for example those of too high ranks.
  3. Only if no file changed since just before it was compressed.
  4. Then the folder, if it is empty.
  5. In a full run the last output is kept with keep_last. Without that option: if it is less than 24 hours old.

The amr file of rank 1 is removed first. Without it the folder is not an output anymore, so an output that is only
partly removed, since the program was interrupted, can not be mistaken for a complete one.
"""
import os
import re
import time

from ramzip.core.errors import RamzipError

RECENT = 24 * 3600                                                  # seconds


def check_options(options):
    """Rule 1"""
    if options['remove_source_files'] and not options['validate']:
        raise RamzipError('remove_source_files needs the test with validate = yes')


def _state(filename):
    s = os.stat(filename)
    return s.st_ino, s.st_size, s.st_mtime_ns


def keep_output(folder, keep_last):
    """Whether the last output of a run, in this folder, is kept. keep_last: True, False or None (not given)"""
    if keep_last is not None:
        return keep_last
    return time.time() - max(entry.stat().st_mtime for entry in os.scandir(folder)) < RECENT


class Source:
    """The files of an output, as they are before it is compressed"""

    def __init__(self, folder):
        if os.path.islink(os.path.normpath(folder)):
            raise RamzipError(f'{folder} is a link. The source files can only be removed from a real folder')
        self.folder = folder
        self.before = {entry.name: _state(entry.path) for entry in os.scandir(folder)}

    def remove(self, stored):
        """stored: names of the files in the compressed file. Returns lines for the log file"""
        path = {name: os.path.join(self.folder, name) for name in stored}
        changed = [name for name in stored
                   if not os.path.isfile(path[name]) or _state(path[name]) != self.before.get(name)]
        if changed:
            raise RamzipError(f'The compressed file is complete, but nothing was removed: {len(changed)} source files '
                              f'changed in the mean time, for example {changed[0]}')
        for name in sorted(stored, key=lambda name: not re.fullmatch(r'amr_\d{5}\.out00001', name)):
            os.remove(path[name])
        left = sorted(os.listdir(self.folder))
        if left:
            return [f'removed {len(path)} source files', f'kept {len(left)} files that are not in the compressed file, '
                    f'for example {os.path.join(self.folder, left[0])}']
        os.rmdir(self.folder)
        return [f'removed {len(path)} source files and the folder']
