"""Deterministic serialization for the centrally fitted soft model."""
from struct import Struct
from .alphabet import Alphabet
from .cdf import CDF
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS, MAX_TOTAL
from .soft_training import SoftModel

_HEADER = Struct('>4sIII')
_COUNT = Struct('>I')


def pack_soft_model(model):
    result = bytearray(_HEADER.pack(b'SCDF', model.alphabet.size, model.categories,
                                    model.precision))
    for table in model.tables:
        for frequency in table.frequencies:
            result.extend(_COUNT.pack(frequency))
    return bytes(result)


def unpack_soft_model(data):
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError('soft model payload must be bytes-like')
    data = bytes(data)
    if len(data) < _HEADER.size:
        raise ValueError('truncated soft model header')
    magic, size, categories, precision = _HEADER.unpack_from(data)
    if magic != b'SCDF' or not 1 <= categories <= MAX_CONTEXTS:
        raise ValueError('unsupported soft model header')
    alphabet = Alphabet(size)
    if categories * size > MAX_MODEL_CELLS or not size <= precision <= MAX_TOTAL:
        raise ValueError('soft model dimensions outside protocol limits')
    expected = _HEADER.size + categories * size * _COUNT.size
    if len(data) != expected:
        raise ValueError('soft model length mismatch')
    stream = (x for x, in _COUNT.iter_unpack(memoryview(data)[_HEADER.size:]))
    tables = tuple(CDF(tuple(next(stream) for _ in range(size))) for _ in range(categories))
    if any(table.total != precision for table in tables):
        raise ValueError('soft model table precision mismatch')
    return SoftModel(alphabet, tables, precision, (), None)
