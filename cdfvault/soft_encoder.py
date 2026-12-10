"""Range-coded payloads driven by per-position soft mixture tables."""
from .bit_writer import BitWriter
from .interval import HALF, QUARTER, TOP, expand, narrow, region
from .soft_mixture import mixture_table
from .soft_weights import unpack_weights


def encode_soft_payload(model, symbols, packed_weights):
    weight_stream = unpack_weights(packed_weights, model.categories)
    if len(weight_stream) != len(symbols):
        raise ValueError('one weight vector is required per symbol')
    low, high, pending_bits = 0, TOP, 0
    writer = BitWriter()

    def emit(bit, following):
        writer.write(bit)
        for _ in range(following):
            writer.write(1 - bit)

    for symbol, weights in zip(symbols, weight_stream):
        table = mixture_table(model.tables, weights, model.precision)
        low, high = narrow(low, high, *table.bounds(symbol), table.total)
        while (offset := region(low, high)) is not None:
            if offset == QUARTER:
                pending_bits += 1
            else:
                emit(int(offset == HALF), pending_bits)
                pending_bits = 0
            low, high = expand(low, high, offset)
    emit(int(low >= QUARTER), pending_bits + 1)
    return writer.result()
