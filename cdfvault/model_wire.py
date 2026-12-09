from struct import Struct
from .alphabet import Alphabet
from .cdf import CDF
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS, MAX_TABLES
from .model import Model

# Header: magic, alphabet size, table count, context count.  The context map
# follows the frequencies as run-length (table index, run length) pairs, so
# shared tables stay compact while every context keeps its identity.
_HEADER = Struct('>4sIII')
_COUNT = Struct('>I')
_RUN = Struct('>II')


def _runs(assignment):
    runs = []
    for index in assignment:
        if runs and runs[-1][0] == index:
            runs[-1][1] += 1
        else:
            runs.append([index, 1])
    return runs


def pack_model(model):
    result = bytearray(_HEADER.pack(b'CDF1', model.alphabet.size, len(model.tables),
                                    len(model.assignment)))
    for table in model.tables:
        for frequency in table.frequencies:
            result.extend(_COUNT.pack(frequency))
    for index, length in _runs(model.assignment):
        result.extend(_RUN.pack(index, length))
    return bytes(result)


def _unpack_assignment(data, start, tables, context_count):
    assignment = []
    while len(assignment) < context_count:
        if start + _RUN.size > len(data):
            raise ValueError('truncated context map')
        index, length = _RUN.unpack_from(data, start)
        start += _RUN.size
        if (index >= tables or not 1 <= length
                or len(assignment) + length > context_count
                or (assignment and assignment[-1] == index)):
            raise ValueError('invalid context map run')
        assignment.extend([index] * length)
    if start != len(data):
        raise ValueError('model context map length mismatch')
    return tuple(assignment)


def unpack_model(data):
    if len(data) < _HEADER.size:
        raise ValueError('truncated model header')
    magic, size, tables, contexts = _HEADER.unpack_from(data)
    if magic != b'CDF1' or not 1 <= tables <= MAX_TABLES or not 1 <= contexts <= MAX_CONTEXTS:
        raise ValueError('unsupported model header')
    alphabet = Alphabet(size)
    if tables * size > MAX_MODEL_CELLS:
        raise ValueError('frequency table exceeds model cell limit')
    stop = _HEADER.size + tables * size * _COUNT.size
    if not stop <= len(data):
        raise ValueError('model length mismatch')
    frequencies = (x for x, in _COUNT.iter_unpack(memoryview(data)[_HEADER.size:stop]))
    pool = tuple(CDF(tuple(next(frequencies) for _ in range(size))) for _ in range(tables))
    return Model(alphabet, pool, _unpack_assignment(data, stop, tables, contexts))
