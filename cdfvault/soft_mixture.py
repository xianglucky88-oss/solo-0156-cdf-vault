"""Per-position mixture CDFs: the encoding distribution needs no registration.

For frame position *n* with integer category weights ``w_nc`` summing to
:data:`~cdfvault.soft_weights.WEIGHT_TOTAL`, the symbol frequency is the
exact integer weighted average of the component table frequencies, re-quantized
to the model precision by the shared largest-remainder rule.  Both encoder and
decoder run the same integer arithmetic, so a fresh probability vector can be
introduced at any position without registering it ahead of time.
"""
from .cdf import CDF
from .quantization import quantize
from .soft_weights import WEIGHT_TOTAL


def mixture_counts(tables, weights):
    """Exact fixed-point weighted average of component symbol frequencies."""
    if len(weights) != len(tables):
        raise ValueError('weights must span every mixture component')
    size = len(tables[0].frequencies)
    totals = [0] * size
    for unit, table in zip(weights, tables):
        if not 0 <= unit <= WEIGHT_TOTAL:
            raise ValueError('weight unit outside fixed-point range')
        frequencies = table.frequencies
        for symbol in range(size):
            totals[symbol] += unit * frequencies[symbol]
    if sum(weights) != WEIGHT_TOTAL:
        raise ValueError('weight units must sum to the fixed-point total')
    return [value // WEIGHT_TOTAL for value in totals]


def mixture_table(tables, weights, precision):
    """Canonical integer :class:`CDF` for one position's weighted context."""
    if weights.count(0) == len(weights) - 1:
        # A one-hot weight vector selects its component table exactly.
        return tables[next(index for index, unit in enumerate(weights) if unit)]
    return CDF(quantize(mixture_counts(tables, weights), precision))
