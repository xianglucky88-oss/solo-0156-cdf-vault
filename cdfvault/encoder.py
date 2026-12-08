from .bit_writer import BitWriter
from .interval import HALF, QUARTER, TOP, expand, narrow, region


def encode_payload(model, symbols, contexts):
    low, high, pending_bits = 0, TOP, 0
    writer = BitWriter()

    def emit(bit, following):
        writer.write(bit)
        for _ in range(following):
            writer.write(1 - bit)

    for symbol, context in zip(symbols, contexts, strict=True):
        table = model.tables[context]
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
