"""Caller-specified precision for phrase frequencies.

The posterior expected frequencies are fractional.  A caller supplies an
integer *precision* ``P`` (the total frequency scale, mirroring the
quantization convention of the CDF Vault package).  Every phrase keeps a
strictly positive integer frequency and the frequencies sum to ``P``; the
extra mass is distributed by the largest-remainder rule with index order as
the deterministic tie breaker.
"""
import math

from .limits import MAX_PRECISION


def validate_precision(precision, phrase_count):
    if precision is None:
        return None
    if type(precision) is not int or not 1 <= precision <= MAX_PRECISION:
        raise ValueError('precision must be a positive integer scale')
    if phrase_count > precision:
        raise ValueError('precision is too small to cover every phrase with a positive frequency')
    return precision


def quantize_frequencies(weights, precision):
    """Quantize positive real ``weights`` into positive ints summing to precision."""
    weights = tuple(weights)
    count = len(weights)
    validate_precision(precision, count)
    if any(type(w) is bool or not isinstance(w, (int, float)) or not math.isfinite(w) or w <= 0
           for w in weights):
        raise ValueError('frequency weights must be finite and strictly positive')
    total = math.fsum(weights)
    if total <= 0:
        raise ValueError('frequency weights must have positive total')
    extra = precision - count
    shares = [w / total * extra for w in weights]
    floors = [math.floor(share) for share in shares]
    frequencies = [1 + floor for floor in floors]
    leftover = extra - sum(floors)
    # Largest remainder wins the extra seats.  Remainders are compared on a
    # 1e-12 grid so that sub-ULP noise from the log-space posterior cannot
    # flip an exact tie; the phrase index is the final deterministic tie break.
    order = sorted(range(count),
                   key=lambda i: (-round(shares[i] - floors[i], 12), i))
    for i in order[:leftover]:
        frequencies[i] += 1
    if sum(frequencies) != precision or any(f <= 0 for f in frequencies):
        raise ValueError('frequency quantization failed')
    return tuple(frequencies)


def normalize_weights(weights):
    """Normalize positive weights into a float probability tuple."""
    weights = tuple(weights)
    if not weights or any(type(w) is bool or not isinstance(w, (int, float))
                         or not math.isfinite(w) or w <= 0 for w in weights):
        raise ValueError('model probabilities must be finite and strictly positive')
    total = math.fsum(weights)
    return tuple(w / total for w in weights)
