from itertools import zip_longest
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS


def histogram(alphabet, context_count, sequences):
    if type(context_count) is not int or not 1 <= context_count <= MAX_CONTEXTS:
        raise ValueError('invalid context count')
    if context_count * alphabet.size > MAX_MODEL_CELLS:
        raise ValueError('frequency table exceeds model cell limit')
    counts = [[0] * alphabet.size for _ in range(context_count)]
    missing = object()
    for symbols, contexts in sequences:
        for symbol, context in zip_longest(symbols, contexts, fillvalue=missing):
            if symbol is missing or type(context) is not int or not 0 <= context < context_count:
                raise ValueError('unpaired or invalid training symbol and context')
            counts[context][alphabet.validate(symbol)] += 1
    return tuple(map(tuple, counts))
