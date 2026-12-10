"""Inverse of :mod:`cdfvault.soft_encoder`."""
from .bit_reader import BitReader
from .interval import TOP, expand, narrow, region, target
from .limits import STATE_BITS
from .soft_mixture import mixture_table
from .soft_weights import unpack_weights


def decode_soft_payload(model, data, bits, symbol_count, packed_weights):
    weight_stream = unpack_weights(packed_weights, model.categories)
    if len(weight_stream) != symbol_count:
        raise ValueError('one weight vector is required per symbol')
    reader = BitReader(data, bits)
    low, high, code = 0, TOP, 0
    for _ in range(STATE_BITS):
        code = (code << 1) | reader.read()
    symbols = []
    for weights in weight_stream:
        table = mixture_table(model.tables, weights, model.precision)
        symbol = table.find(target(low, high, code, table.total))
        symbols.append(symbol)
        low, high = narrow(low, high, *table.bounds(symbol), table.total)
        while (offset := region(low, high)) is not None:
            low, high = expand(low, high, offset)
            code = ((code - offset) << 1) | reader.read()
    return tuple(symbols)
