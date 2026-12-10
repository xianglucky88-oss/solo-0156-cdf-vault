from math import fsum, log2
from .context import history_window
from .symbols import symbol_tuple


def expected_bits(model, symbols, history=()):
    window = history_window(model.alphabet, model.order, history)
    symbols = symbol_tuple(model.alphabet, symbols)

    def costs():
        for symbol in symbols:
            table = model.tables[window.id]
            yield log2(table.total / table.frequencies[symbol])
            window.push(symbol)

    return fsum(costs())
