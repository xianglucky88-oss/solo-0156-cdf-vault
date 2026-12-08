from itertools import islice, zip_longest
from .limits import MAX_SYMBOLS


def pair_blocks(symbols, contexts, block_size):
    if type(block_size) is not int or not 1 <= block_size <= MAX_SYMBOLS:
        raise ValueError('block size outside frame limit')
    missing = object()
    pairs = zip_longest(symbols, contexts, fillvalue=missing)
    while block := tuple(islice(pairs, block_size)):
        if any(symbol is missing or context is missing for symbol, context in block):
            raise ValueError('symbol/context length mismatch')
        left, right = zip(*block)
        yield left, right
