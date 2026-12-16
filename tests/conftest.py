"""The tests use the output in tests/data. pip install . first, or: PYTHONPATH=src pytest tests"""
import os
import shutil

import pytest

import ramzip as rz

COMPRESSED = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'output_00208.ramz')


@pytest.fixture(scope='session')
def compressed():
    """A lossless compressed file"""
    return COMPRESSED


@pytest.fixture(scope='session')
def original(tmp_path_factory):
    """The output itself. Only to read from"""
    return rz.unzip(COMPRESSED, str(tmp_path_factory.mktemp('original') / 'output_00208'), quiet=True)


@pytest.fixture
def output(original, tmp_path, monkeypatch):
    """A copy that can be changed and removed. The test runs in the folder above it"""
    monkeypatch.chdir(tmp_path)
    return shutil.copytree(original, tmp_path / 'output_00208').name


@pytest.fixture
def run(original, tmp_path, monkeypatch):
    """Folder 'data' with three outputs and some other files. They are 3 days old"""
    monkeypatch.chdir(tmp_path)
    for number in (1, 2, 3):
        shutil.copytree(original, tmp_path / 'data' / f'output_{number:05d}')
    (tmp_path / 'data' / 'LOG').mkdir()
    (tmp_path / 'data' / 'LOG' / 'in_1.nml').write_text('&RUN_PARAMS\n/\n')
    (tmp_path / 'data' / 'stars.dat').write_text('stars')
    (tmp_path / 'data' / 'courant.log').write_text('debug')
    (tmp_path / 'input.nml').write_text('&RUN_PARAMS\n/\n')
    for path, _, names in os.walk(tmp_path / 'data'):
        for name in names:
            old = os.path.getmtime(os.path.join(path, name)) - 3 * 86400
            os.utime(os.path.join(path, name), (old, old))
    return 'data'
