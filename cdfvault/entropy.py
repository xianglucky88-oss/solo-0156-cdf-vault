from math import fsum, log2
from .context import context_ids
from .symbols import frame_symbols


def expected_bits(model, symbols, contexts):
    contexts = context_ids(contexts, len(model.tables))
    symbols = frame_symbols(model.alphabet, symbols, len(contexts))
    return fsum(log2(model.tables[c].total / model.tables[c].frequencies[s])
                for s, c in zip(symbols, contexts))
