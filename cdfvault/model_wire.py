from struct import Struct
from .alphabet import Alphabet
from .cdf import CDF
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS
from .model import Model

_HEADER = Struct('>4sII')
_COUNT = Struct('>I')


def pack_model(model):
    result = bytearray(_HEADER.pack(b'CDF1', model.alphabet.size, len(model.tables)))
    for table in model.tables:
        for frequency in table.frequencies:
            result.extend(_COUNT.pack(frequency))
    return bytes(result)


def unpack_model(data):
    if len(data) < _HEADER.size:
        raise ValueError('truncated model header')
    magic, size, contexts = _HEADER.unpack_from(data)
    if magic != b'CDF1' or not 1 <= contexts <= MAX_CONTEXTS:
        raise ValueError('unsupported model header')
    alphabet = Alphabet(size)
    if contexts * size > MAX_MODEL_CELLS:
        raise ValueError('frequency table exceeds model cell limit')
    if len(data) != _HEADER.size + contexts * size * _COUNT.size:
        raise ValueError('model length mismatch')
    frequencies = (x for x, in _COUNT.iter_unpack(memoryview(data)[_HEADER.size:]))
    return Model(alphabet, tuple(CDF(tuple(next(frequencies) for _ in range(size))) for _ in range(contexts)))
