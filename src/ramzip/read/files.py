"""Small files that do not belong to a rank, for example info_00168.txt and stars_output.dat."""
import re

from ramzip.core.restore import read_amr_header


def read_file(reader, name):
    """Contents of the first file that starts with 'name' and does not belong to a rank, for example stars_output.dat.
    For an amr file: the header of the file of rank 1"""
    if name.startswith('amr_'):
        return read_amr_header(reader).words().tobytes()
    for i, other in enumerate(reader.meta['other']):
        if other.startswith(name):
            return reader.array('other', i).tobytes()
    raise FileNotFoundError(f'{name} is not in the compressed file')


def read_info(reader):
    """The numbers in the info file, as text: {name: value}. Empty if there is no info file"""
    try:
        text = read_file(reader, 'info_').decode()
    except FileNotFoundError:
        return {}
    return dict(re.findall(r'(?m)^\s*(\w+)\s*=\s*(\S+)', text))
