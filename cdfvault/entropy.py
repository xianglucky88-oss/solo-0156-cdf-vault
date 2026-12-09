from math import fsum, log2
from .context import context_ids
from .symbols import frame_symbols


def expected_bits(model, symbols, contexts):
    contexts = context_ids(contexts, model.context_count)
    symbols = frame_symbols(model.alphabet, symbols, len(contexts))
    return fsum(log2(model.table(c).total / model.table(c).frequencies[s])
                for s, c in zip(symbols, contexts))
