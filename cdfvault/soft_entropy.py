"""Cross-entropy accounting under the per-position soft mixture tables."""
from math import fsum, log2
from .soft_mixture import mixture_table
from .soft_weights import canonical_weights, unpack_weights


def soft_expected_bits(model, symbols, weights):
    packed = canonical_weights(weights, model.categories)
    weight_stream = unpack_weights(packed, model.categories)
    symbols = tuple(symbols)
    if len(symbols) != len(weight_stream):
        raise ValueError('one probability vector is required per symbol')
    terms = []
    for symbol, position_weights in zip(symbols, weight_stream):
        table = mixture_table(model.tables, position_weights, model.precision)
        terms.append(log2(table.total / table.frequencies[symbol]))
    return fsum(terms)
