from .bit_reader import BitReader
from .interval import TOP, expand, narrow, region, target
from .limits import STATE_BITS


def decode_payload(model, data, bit_count, symbol_count, window):
    reader = BitReader(data, bit_count)
    low, high, code = 0, TOP, 0
    for _ in range(STATE_BITS):
        code = (code << 1) | reader.read()
    symbols = []
    for _ in range(symbol_count):
        table = model.tables[window.id]
        symbol = table.find(target(low, high, code, table.total))
        symbols.append(symbol)
        window.push(symbol)
        low, high = narrow(low, high, *table.bounds(symbol), table.total)
        while (offset := region(low, high)) is not None:
            low, high = expand(low, high, offset)
            code = ((code - offset) << 1) | reader.read()
    return tuple(symbols)
