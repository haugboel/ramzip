"""Every rule of -remove-source-files. See the top of remove.py"""
import os
import shutil
import signal
import subprocess
import sys

import pytest

import ramzip as rz
from ramzip import compress, remove, uncompress
from ramzip.core import container


def files(folder):
    return sorted(os.listdir(folder))


def test_remove(output):
    rz.zip(output, remove_source_files=True, lossy=True)
    assert not os.path.exists(output) and os.path.exists('output_00208.ramz')


def test_leftover_files_are_kept(output):
    shutil.copy(f'{output}/amr_00208.out00001', f'{output}/amr_00208.out00007')
    rz.zip(output, remove_source_files=True)
    assert files(output) == ['amr_00208.out00007']
    assert 'kept 1 files' in open('ramzip.log').read()


def test_needs_validation(output):
    with pytest.raises(rz.RamzipError, match='validate'):
        rz.zip(output, remove_source_files=True, validate=False)
    assert len(files(output)) == 5


def test_existing_compressed_file(output):
    open('output_00208.ramz', 'w').write('something else')
    with pytest.raises(rz.RamzipError, match='exists'):
        rz.zip(output, remove_source_files=True)
    assert len(files(output)) == 5
    rz.zip(output, remove_source_files=True, force=True)
    assert not os.path.exists(output)
    assert len(os.listdir(rz.unzip('output_00208.ramz'))) == 5


def test_link_to_output(output):
    os.symlink(output, 'output_00209')
    for name in ('output_00209', 'output_00209/'):
        with pytest.raises(rz.RamzipError, match='link'):
            rz.zip(name, remove_source_files=True)
    assert len(files(output)) == 5


def test_source_changes(output, monkeypatch):
    """RAMSES writes to the output after the tests"""
    commit = container.Writer.commit

    def change(self):
        with open(f'{output}/info_00208.txt', 'a') as f:
            f.write('new')
        commit(self)
    monkeypatch.setattr(container.Writer, 'commit', change)
    with pytest.raises(rz.RamzipError, match='nothing was removed'):
        rz.zip(output, remove_source_files=True)
    assert len(files(output)) == 5


def test_failed_validation(output, monkeypatch):
    monkeypatch.setattr(compress.validate, 'check', lambda rows, options: ['a difference'])
    with pytest.raises(rz.RamzipError, match='a difference'):
        rz.zip(output, remove_source_files=True)
    assert len(files(output)) == 5 and not os.path.exists('output_00208.ramz')


def test_no_space(output, monkeypatch):
    usage = shutil.disk_usage('.')
    monkeypatch.setattr(uncompress.shutil, 'disk_usage', lambda path: usage._replace(free=1000))
    with pytest.raises(rz.RamzipError, match='Not enough space.*-validate-folder'):
        rz.zip(output, remove_source_files=True)
    assert len(files(output)) == 5 and files('.') == ['output_00208', 'ramzip.log']


@pytest.mark.parametrize('number', [signal.SIGTERM, signal.SIGINT, signal.SIGKILL])
def test_interrupted(output, tmp_path, number):
    (tmp_path / 'validate').mkdir()
    program = f'import sys; sys.path[:0] = {sys.path!r}; from ramzip.commands import ramzip; ramzip()'
    process = subprocess.Popen([sys.executable, '-c', program, '-remove-source-files', '-validate-folder', 'validate',
                                output], stdout=subprocess.PIPE, text=True)
    for line in process.stdout:
        if 'uncompressing to' in line:
            process.send_signal(number)
            break
    process.communicate()
    assert process.returncode != 0
    assert len(files(output)) == 5 and not os.path.exists('output_00208.ramz')
    if number != signal.SIGKILL:
        assert files('validate') == [] and not os.path.exists('output_00208.ramz.incomplete')
    rz.zip(output, remove_source_files=True)
    assert not os.path.exists(output)


def test_unzip(output):
    rz.zip(output, remove_source_files=True)
    for wrong in (dict(headers=True), dict(info=True)):
        with pytest.raises(rz.RamzipError):
            rz.unzip('output_00208.ramz', remove_source_files=True, **wrong)
    rz.unzip('output_00208.ramz', remove_source_files=True)
    assert len(files(output)) == 5 and not os.path.exists('output_00208.ramz')


def test_run(run):
    """Without removing: what is done is skipped, and the command can be repeated"""
    rz.zip(run, 'compressed', run=True, lossy=True, lossless_every=2, lossless_outputs=[3])
    assert files('compressed') == ['LOG', 'output_00001.ramz', 'output_00002.ramz', 'output_00003.ramz', 'ramzip.log',
                                'run', 'stars.dat']
    assert [rz.info(n, 'compressed')['lossless'] for n in (1, 2, 3)] == [False, True, True]
    assert files('compressed/run') == ['input.nml'] and len(files(run)) == 6
    inode = os.stat('compressed/output_00001.ramz').st_ino
    rz.zip(run, 'compressed', run=True)
    assert os.stat('compressed/output_00001.ramz').st_ino == inode
    with pytest.raises(rz.RamzipError, match='3 outputs have a compressed file already'):
        rz.zip(run, 'compressed', run=True, remove_source_files=True)
    assert len(files(run)) == 6


def test_run_remove_all(run):
    rz.zip(run, 'compressed', run=True, remove_source_files=True)
    assert files(run) == ['LOG', 'courant.log', 'stars.dat']


def test_run_keeps_last(run):
    rz.zip(run, 'compressed', run=True, remove_source_files=True, keep_last=True)
    assert files(run) == ['LOG', 'courant.log', 'output_00003', 'stars.dat']
    assert len(files('compressed')) == 7
    rz.zip(run, 'compressed', run=True, remove_source_files=True, keep_last=True)          # can be repeated
    assert files(run) == ['LOG', 'courant.log', 'output_00003', 'stars.dat']


def test_run_keeps_recent_last(run):
    os.utime(f'{run}/output_00003/info_00208.txt')
    assert remove.keep_output(f'{run}/output_00003', None) and not remove.keep_output(f'{run}/output_00002', None)
    rz.zip(run, 'compressed', run=True, remove_source_files=True)
    assert files(run) == ['LOG', 'courant.log', 'output_00003', 'stars.dat']
    rz.zip(run, 'compressed', run=True, remove_source_files=True, keep_last=False, force=True)
    assert files(run) == ['LOG', 'courant.log', 'stars.dat']


def test_run_in_the_same_folder(run):
    shutil.copy(f'{run}/output_00001/amr_00208.out00001', f'{run}/output_00001/amr_00208.out00009')
    for _ in range(2):
        rz.zip(run, run, run=True, remove_source_files=True)
        assert files(run) == ['LOG', 'courant.log', 'output_00001', 'output_00001.ramz', 'output_00002.ramz',
                              'output_00003.ramz', 'ramzip.log', 'run', 'stars.dat']
        assert files(f'{run}/output_00001') == ['amr_00208.out00009']


def test_run_with_bad_output(run):
    os.remove(f'{run}/output_00002/hydro_00208.out00001')
    with pytest.raises(rz.RamzipError, match='1 outputs and 0 other files failed: output_00002'):
        rz.zip(run, 'compressed', run=True, remove_source_files=True)
    assert len(files(f'{run}/output_00002')) == 4
    assert not os.path.exists(f'{run}/output_00001') and not os.path.exists(f'{run}/output_00003')
