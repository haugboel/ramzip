"""Compress and restore one output, options and commands"""
import filecmp
import os

import numpy as np
import pytest

import ramzip as rz
from ramzip import commands, options
from ramzip.core import container, layout


def same(a, b):
    """The folders have the same files, and these have the same contents"""
    names = sorted(os.listdir(a))
    return names == sorted(os.listdir(b)) and filecmp.cmpfiles(a, b, names, shallow=False)[0] == names


def test_default_is_lossless(output):
    assert rz.zip(output) == 'output_00208.ramz'
    assert rz.info('output_00208.ramz')['lossless']
    assert same(output, rz.unzip('output_00208.ramz', 'restored'))


def test_lossy(output, tmp_path):
    (tmp_path / 'archive').mkdir()
    name = rz.zip(output, 'archive', lossy=True)
    assert name == os.path.join('archive', 'output_00208.ramz')
    info = rz.info(208, datadir='archive')
    assert not info['lossless'] and info['stored_type']['hydro'] == 'f4'
    assert 'rounded from 64 bit to 32 bit' in str(info)
    assert rz.unzip(name, 'restored', info=True) == info and not os.path.exists('restored')


def test_potential(output):
    rz.zip(output, gravity='potential')
    assert not rz.info('output_00208.ramz')['lossless']


def test_lossy_with_tiny_numbers(output):
    """Numbers below 1e-38 have a large relative error in single precision. That is not a mistake"""
    name = f'{output}/hydro_00208.out00001'
    words = np.fromfile(name, '<i4')
    _, start = layout.header(words, 'hydro', 'f8', 'f8')
    start += 6                                          # level, number of octs
    words[start + 1:start + 1 + words[start] // 4].view('f8')[:] = 1.2345e-42
    words.tofile(name)
    rz.zip(output, lossy=True)


def test_differences_in_log(output):
    """Lossy: the grid variables differ from the original by at most the rounding to single precision"""
    rz.zip(output, lossy=True)
    rows = [line.split() for line in open('ramzip.log') if line.startswith(('hydro ', 'grav '))]
    assert len(rows) == 15 and all(0 < float(row[-2]) <= 2.0**-24 for row in rows)


def test_existing_file(output):
    rz.zip(output, lossy=True)
    before = os.stat('output_00208.ramz')
    with pytest.raises(rz.RamzipError, match='exists already'):
        rz.zip(output)
    assert os.stat('output_00208.ramz').st_ino == before.st_ino
    rz.zip(output, force=True)
    assert rz.info('output_00208.ramz')['lossless']


def test_headers_and_force(compressed, tmp_path):
    folder = rz.unzip(compressed, str(tmp_path / 'new'), headers=True)
    assert sorted(os.listdir(folder)) == ['header_00208.txt', 'info_00208.txt']
    with pytest.raises(rz.RamzipError, match='-force'):
        rz.unzip(compressed, folder)
    rz.unzip(compressed, folder, force=True)
    assert len(os.listdir(folder)) == 5


@pytest.mark.parametrize('where', [0.02, 0.5, 0.999])
def test_damaged_file(compressed, tmp_path, where):
    data = bytearray(open(compressed, 'rb').read())
    data[int(where * len(data))] ^= 1
    (tmp_path / 'bad.ramz').write_bytes(data)
    with pytest.raises(Exception):
        rz.unzip(str(tmp_path / 'bad.ramz'), str(tmp_path / 'new'), remove_source_files=True)
    assert (tmp_path / 'bad.ramz').exists()


def test_truncated_file(compressed, tmp_path):
    (tmp_path / 'bad.ramz').write_bytes(open(compressed, 'rb').read()[:-100])
    with pytest.raises(rz.RamzipError, match='incomplete'):
        rz.info(str(tmp_path / 'bad.ramz'))


def test_other_format_version(output, monkeypatch):
    rz.zip(output)
    monkeypatch.setattr(container, 'FORMAT', container.FORMAT + 1)
    for function in (rz.info, rz.unzip, rz.cell, rz.cube):
        with pytest.raises(rz.RamzipError, match='format version'):
            function('output_00208.ramz')


def test_wrong_options(output, tmp_path):
    for wrong in (dict(lossless=True, grid='single'), dict(lossless=True, lossy=True), dict(grid='f4'),
                  dict(threads=0), dict(lossless_every=10),
                  dict(keep_last=True), dict(zstd_level=30)):
        with pytest.raises(rz.RamzipError):
            rz.zip(output, **wrong)
    with pytest.raises(TypeError):
        rz.zip(output, no_such_option=1)
    assert not os.path.exists('output_00208.ramz') and not os.path.exists('output_00208.ramz.incomplete')


def test_options_file(tmp_path):
    name = str(tmp_path / 'my.ini')
    rz.zip(write_options=name)
    text = open(name).read()
    assert options.get_options('zip', {'options': name}).items() >= options.LOSSLESS.items()
    open(name, 'w').write(text.replace('\ngrid = native', '\ngrid = single'))
    for given, grid in (({}, 'single'), ({'lossless': True}, 'native'), ({'grid': 'native'}, 'native')):
        assert options.get_options('zip', {'options': name, **given})['grid'] == grid
    for wrong in (text.replace('\ngravity = full', ''), text + '\nunknown = 1',
                  text.replace('threads = 32', 'threads = x')):
        open(name, 'w').write(wrong)
        with pytest.raises(rz.RamzipError):
            options.get_options('zip', {'options': name})


@pytest.mark.parametrize('command', ['zip', 'unzip'])
def test_command_has_the_options_of_the_function(command):
    known = options.of_command(command)
    parsed = vars(commands.make_parser(command).parse_args([]))
    assert set(parsed) == set(known) | {'source', 'target'}


def test_spelling_of_options():
    def parse(text):
        return vars(commands.make_parser('zip').parse_intermixed_args(text.split()))
    first = parse('-lossless -zstd-level 3 -no-keep-last -f a b')
    assert first == parse('a --lossless --zstd_level 3 b -no_keep_last --force')
    assert first['keep_last'] == 'no' and first['source'] == 'a' and first['target'] == 'b'


def test_cell_and_cube(compressed):
    cells = rz.cell(compressed, lmax=10)
    assert np.isclose((cells['dx']**3).sum(), 1.0)
    cube, offset = rz.cube(compressed, lmax=5)
    assert cube.shape == (32, 32, 32) and offset == [1, 32] * 3
    mean = (cells['v'][:, 0] * cells['dx']**3).sum()
    fine, _ = rz.cube(compressed, lmax=7)
    assert np.isclose(fine.astype('f8').mean(), mean, rtol=1e-2)
    # a region across the sides of the box
    moved, _ = rz.cube(compressed, r=(0, 0, 0), lmax=5)
    assert np.array_equal(np.roll(moved, (16, 16, 16), (0, 1, 2)), cube)
    part = rz.cell(compressed, r=(0, 0.5, 0.5), dr=(0.5, 1, 1), lmax=10)
    inside = (cells['r'][:, 0] < 0.25) | (cells['r'][:, 0] > 0.75)
    assert part['dx'].size == inside.sum()
