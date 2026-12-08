from itertools import islice


def frame_symbols(alphabet, symbols, expected):
    result = tuple(alphabet.validate(symbol) for symbol in islice(symbols, expected + 1))
    if len(result) != expected:
        raise ValueError('symbol count does not match contexts')
    return result
