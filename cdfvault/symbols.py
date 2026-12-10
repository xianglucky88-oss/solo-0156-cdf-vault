from itertools import islice
from .limits import MAX_SYMBOLS


def symbol_tuple(alphabet, symbols):
    result = tuple(alphabet.validate(symbol) for symbol in islice(symbols, MAX_SYMBOLS + 1))
    if len(result) > MAX_SYMBOLS:
        raise ValueError('symbol stream exceeds frame limit')
    return result
