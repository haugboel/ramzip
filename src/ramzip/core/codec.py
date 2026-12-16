"""Lossless coding of arrays: byte shuffle + zstd, and residuals between floating point bit patterns."""
import threading

import numpy as np
import zstandard
from numba import njit

from ramzip.core.errors import RamzipError

_local = threading.local()      # zstd (de)compressors may not be shared between threads


@njit(nogil=True, cache=True)
def _shuffle(src, dst, size):
    """Group byte 0 of all items, then byte 1, ... Similar bytes end up together, which helps zstd."""
    n = src.size // size
    for b in range(size):
        for i in range(n):
            dst[b * n + i] = src[i * size + b]


@njit(nogil=True, cache=True)
def _unshuffle(src, dst, size):
    n = src.size // size
    for b in range(size):
        for i in range(n):
            dst[i * size + b] = src[b * n + i]


def pack(array, level):
    """Compress an array. The zstd frame contains a checksum of the content."""
    raw = np.ascontiguousarray(array).reshape(-1).view('u1')
    shuffled = np.empty_like(raw)
    _shuffle(raw, shuffled, array.itemsize)
    if getattr(_local, 'level', None) != level:
        _local.compressor = zstandard.ZstdCompressor(level=level, write_checksum=True)
        _local.level = level
    return _local.compressor.compress(shuffled.data)


def unpack(data, dtype):
    """Inverse of pack. Returns a one-dimensional array."""
    dtype = np.dtype(dtype)
    if not hasattr(_local, 'decompressor'):
        _local.decompressor = zstandard.ZstdDecompressor()
    try:
        raw = np.frombuffer(_local.decompressor.decompress(data), 'u1')
    except zstandard.ZstdError as error:
        raise RamzipError(f'The compressed file is damaged: {error}') from None
    out = np.empty_like(raw)
    _unshuffle(raw, out, dtype.itemsize)
    return out.view(dtype)


# Residuals. A real number is mapped to an integer such that neighbouring reals are neighbouring integers.
# The residual is the (wrapping) difference of two such integers, with the sign moved to the lowest bit.
# Every step is a one-to-one map of all bits, so this is lossless also for -0.0, NaN and Inf.
# The functions work for 4 and 8 byte numbers. 'integer' below converts a result back to that size.

@njit(nogil=True, cache=True, inline='always')
def _ordered(i, size):
    return i ^ ((i >> (8 * size - 1)) & ((np.int64(1) << (8 * size - 1)) - 1))


@njit(nogil=True, cache=True)
def split_residual(value, pred, mask, residual, plain):
    """value, pred are integer views of reals. Residuals go to residual, unpredicted values to plain."""
    integer, size = value.dtype.type, value.itemsize
    r = p = 0
    for i in range(value.size):
        if mask[i]:
            d = integer(_ordered(value[i], size) - _ordered(pred[i], size))
            residual[r] = integer((d << 1) ^ (d >> (8 * size - 1)))
            r += 1
        else:
            plain[p] = value[i]
            p += 1


@njit(nogil=True, cache=True)
def merge_residual(value, pred, mask, residual, plain):
    """Inverse of split_residual"""
    integer, size = value.dtype.type, value.itemsize
    r = p = 0
    for i in range(value.size):
        if mask[i]:
            z = residual[r]
            r += 1
            d = ((z >> 1) & ((np.int64(1) << (8 * size - 1)) - 1)) ^ -(z & 1)
            value[i] = _ordered(integer(_ordered(pred[i], size) + d), size)
        else:
            value[i] = plain[p]
            p += 1


def _as_integers(x, dtype):
    """Flat integer view of x after conversion to dtype"""
    with np.errstate(over='ignore'):
        return np.ascontiguousarray(x, dtype).reshape(-1).view(f'i{np.dtype(dtype).itemsize}')


def encode(value, pred, mask, level):
    """Compress reals using a prediction where mask is set, or everywhere if it is None. Falls back to no prediction if
    that is smaller. Returns a list of 1 (no prediction) or 2 (residuals, unpredicted values) compressed buffers."""
    if mask is None:
        mask = np.ones(value.shape, '?')
    integers = _as_integers(value, value.dtype)
    direct = [pack(integers, level)]
    if not mask.any():
        return direct
    n = int(np.count_nonzero(mask))
    residual, plain = np.empty(n, integers.dtype), np.empty(integers.size - n, integers.dtype)
    split_residual(integers, _as_integers(pred, value.dtype), mask.reshape(-1), residual, plain)
    coded = [pack(residual, level), pack(plain, level)]
    return coded if sum(map(len, coded)) < len(direct[0]) else direct


def decode(buffers, dtype, predict):
    """Inverse of encode. dtype is the type of the reals. predict() returns (pred, mask), and is only called if a
    prediction was used"""
    if len(buffers) == 1:
        return unpack(buffers[0], dtype)
    pred, mask = predict()
    pred = _as_integers(pred, dtype)
    mask = np.ones(pred.size, '?') if mask is None else mask.reshape(-1)
    value = np.empty_like(pred)
    merge_residual(value, pred, mask, unpack(buffers[0], pred.dtype), unpack(buffers[1], pred.dtype))
    return value.view(dtype)


@njit(nogil=True, cache=True)
def _gather(mask, number, use, position):
    """For 8 values per oct, predicted if the bit in mask is set: which values of the octs 'number' are predicted, and
    where is each value in the buffer with residuals or in the one with unpredicted values"""
    r = p = j = 0
    for i in range(mask.size):
        wanted = j < number.size and number[j] == i
        for c in range(8):
            predicted = mask[i] >> c & 1
            if wanted:
                use[j, c] = predicted
                position[j, c] = r if predicted else p
            r, p = r + predicted, p + 1 - predicted
        j += wanted


def decode_part(buffers, dtype, mask, number, pred):
    """Like decode, but only for some octs. mask: one byte for each oct in the block, see model.bits.
    number: which octs to decode, in increasing order. pred: predictions for these octs (n, 8)"""
    if len(buffers) == 1:
        return unpack(buffers[0], dtype).reshape(-1, 8)[number]
    use, position = np.empty((number.size, 8), '?'), np.empty((number.size, 8), 'i8')
    _gather(mask, number, use, position)
    integer = f'i{np.dtype(dtype).itemsize}'
    value = np.empty(use.size, integer)
    merge_residual(value, _as_integers(pred, dtype), use.reshape(-1), unpack(buffers[0], integer)[position[use]],
                   unpack(buffers[1], integer)[position[~use]])
    return value.view(dtype).reshape(-1, 8)
