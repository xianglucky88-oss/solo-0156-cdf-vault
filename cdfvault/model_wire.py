from struct import Struct
from .alphabet import Alphabet
from .cdf import CDF
from .context import context_count
from .model import Model

_HEADER = Struct('>4sIII')
_COUNT = Struct('>I')


def pack_model(model):
    result = bytearray(_HEADER.pack(b'CDF2', model.alphabet.size, model.order, len(model.tables)))
    for table in model.tables:
        for frequency in table.frequencies:
            result.extend(_COUNT.pack(frequency))
    return bytes(result)


def unpack_model(data):
    if len(data) < _HEADER.size:
        raise ValueError('truncated model header')
    magic, size, order, contexts = _HEADER.unpack_from(data)
    if magic != b'CDF2':
        raise ValueError('unsupported model header')
    alphabet = Alphabet(size)
    if contexts != context_count(alphabet.size, order):
        raise ValueError('model table count does not match history order')
    if len(data) != _HEADER.size + contexts * size * _COUNT.size:
        raise ValueError('model length mismatch')
    frequencies = (x for x, in _COUNT.iter_unpack(memoryview(data)[_HEADER.size:]))
    return Model(alphabet, order, tuple(CDF(tuple(next(frequencies) for _ in range(size))) for _ in range(contexts)))
