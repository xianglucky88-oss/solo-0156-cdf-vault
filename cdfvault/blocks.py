from itertools import islice
from .limits import MAX_SYMBOLS


def blocks(symbols, block_size):
    if type(block_size) is not int or not 1 <= block_size <= MAX_SYMBOLS:
        raise ValueError('block size outside frame limit')
    stream = iter(symbols)
    while block := tuple(islice(stream, block_size)):
        yield block
