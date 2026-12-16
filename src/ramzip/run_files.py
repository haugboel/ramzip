"""Copy everything that RAMSES needs to continue a run, except the outputs. Used by full_run.py.

  data folder:  all files that are not in a folder output_NNNNN. For example stars.dat, static_snii.dat, and the
                folder LOG with the executable and namelist of every job. They keep their place. Not copied are
                files from debugging RAMSES, see NOT_NEEDED.
  run folder:   the folder above the data folder. Its namelists and job scripts (*.nml*, *.sh) go to the folder 'run'.
  tabledir:     tables for supernovae, if a namelist has do_sne = true. They go to the folder 'run/tabledir'.

Everything else that a restart uses is in the output. The random forcing is computed again from the seed in the
namelist. A file is only copied if its size or modification time differs from that of the copy.
"""
import filecmp
import fnmatch
import os
import re
import shutil

OUTPUT = r'output_\d{5}'
NOT_NEEDED = ['courant.log', 'trace_*.log', 'debug_*.dat', 'bitwise.*', 'interpol_hydro_*.dat',     # debugging
              'ramzip.log', '*.ramz', '*.incomplete']                                               # from ramzip


def _copy(source, target):
    """Copy, and compare the contents. Returns True if the file was copied, False if that was done before"""
    old = os.stat(source)
    if os.path.exists(target):
        new = os.stat(target)
        if (old.st_size, int(old.st_mtime)) == (new.st_size, int(new.st_mtime)):
            return False
    os.makedirs(os.path.dirname(target), exist_ok=True)
    temporary = target + '.incomplete'
    shutil.copy2(source, temporary)
    if not filecmp.cmp(source, temporary, shallow=False):
        os.remove(temporary)
        raise IOError('the copy is different. Did RAMSES write to the file? Repeat the command')
    os.replace(temporary, target)
    return True


def namelist_value(text, name):
    """Value of a variable in a namelist, without quotes, or None. The last one counts. ! starts a comment"""
    text = '\n'.join(line.split('!')[0] for line in text.splitlines())
    found = re.findall(rf'(?i)(?<!\w){name}\s*=\s*(\'[^\']*\'|"[^"]*"|[^\s,/]+)', text)
    return found[-1].strip('\'"') if found else None


def is_executable(filename):
    with open(filename, 'rb') as f:
        return os.access(filename, os.X_OK) and f.read(4) == b'\x7fELF'


def _files_in(folder, warnings):
    """Relative names of all files in a folder, but not in the folders output_NNNNN"""
    def fail(error):
        raise error
    for path, folders, names in os.walk(folder, onerror=fail):
        for name in [name for name in folders if os.path.islink(os.path.join(path, name))]:
            if not re.fullmatch(OUTPUT, name):
                warnings.append(f'not copied, since it is a link to a folder: {os.path.join(path, name)}')
        if path == folder:
            folders[:] = [name for name in folders if not re.fullmatch(OUTPUT, name)]
            names = [name for name in names if not any(fnmatch.fnmatch(name, pattern) for pattern in NOT_NEEDED)]
        yield from (os.path.relpath(os.path.join(path, name), folder) for name in names)


def _table_folders(namelists, run_folder):
    """Folders with tables for supernovae that the namelists use"""
    folders = set()
    for filename in namelists:
        with open(filename, errors='replace') as f:
            text = f.read()
        if (namelist_value(text, 'do_sne') or 'f').strip('.').lower().startswith('t'):
            folders.add(os.path.join(run_folder, namelist_value(text, 'tabledir') or 'patch/mhd/troels/supernovae'))
    return sorted(folders)


def copy_run_files(source, target_folder):
    """Returns the lines for the log file, and the number of files that could not be copied"""
    data_folder, target_folder = os.path.realpath(source), os.path.realpath(target_folder)
    run_folder = os.path.dirname(data_folder)
    warnings = []

    pairs = [(os.path.join(data_folder, name), os.path.join(target_folder, name))
             for name in _files_in(data_folder, warnings)]
    pairs += [(os.path.join(run_folder, name), os.path.join(target_folder, 'run', name))
              for name in sorted(os.listdir(run_folder)) if fnmatch.fnmatch(name, '*.nml*') or name.endswith('.sh')]
    warnings += [f'not copied, since it is not a file: {source}' for source, _ in pairs if not os.path.isfile(source)]
    pairs = [pair for pair in pairs if os.path.isfile(pair[0])]

    namelists = [source for source, _ in pairs if re.search(r'\.nml|^in_\d', os.path.basename(source))]
    if not namelists:
        warnings.append('no namelist found. Store it yourself')
    if not any(is_executable(source) for source, _ in pairs):
        warnings.append(f'no RAMSES executable found in {data_folder}. Store it, or the source code, yourself')
    for i, folder in enumerate(_table_folders(namelists, run_folder)):
        target = os.path.join(target_folder, 'run', f'tabledir{i or ""}')
        if os.path.isdir(folder):
            pairs += [(os.path.join(folder, name), os.path.join(target, name))
                      for name in sorted(os.listdir(folder)) if os.path.isfile(os.path.join(folder, name))]
        else:
            warnings.append(f'the folder with supernova tables does not exist: {folder}')

    copied, size, errors = 0, 0, []
    for source, target in pairs:
        try:
            if _copy(source, target):
                copied, size = copied + 1, size + os.path.getsize(target)
        except OSError as error:
            errors.append(f'{source}: {error}')
    present = len(pairs) - copied - len(errors)
    lines = [f'other files: {copied} copied ({size / 1e6:.0f} MB), {present} were there already, {len(errors)} failed']
    return lines + [f'WARNING: {w}' for w in warnings] + [f'FAILED: {e}' for e in errors], len(errors)
