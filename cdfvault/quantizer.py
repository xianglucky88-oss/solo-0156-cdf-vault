"""Ordered scalar quantization learned from real-valued calibration samples.

The learned object is a shared ordered partition of the feature line.  Every
interval owns one reconstruction value, so the archive layer only ever sees
integer codewords while readers can still recover the real feature values
stored in the model.
"""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import zip_longest
from math import isfinite, log2, nextafter

from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS, MAX_TOTAL

_MISSING = object()


def _number(value, name='value'):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{name} must be a real number')
    result = float(value)
    if not isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result if result else 0.0  # canonicalise zero (-0.0 -> 0.0)


def _weight(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('weight must be a real number')
    result = float(value)
    if not isfinite(result) or result < 0:
        raise ValueError('weight must be finite and nonnegative')
    return result


@dataclass(frozen=True, slots=True)
class Samples:
    """Canonical aggregated calibration data.

    ``values`` lists every distinct feature once, ascending.  ``counts[i][c]``
    is how often ``values[i]`` occurred under context ``c``.  ``totals`` holds
    the per-context sample counts.  This representation depends only on the
    multiset of calibration samples, never on station boundaries or order.
    """

    values: tuple
    counts: tuple
    totals: tuple
    contexts: int

    def __post_init__(self):
        values = tuple(_number(value, 'feature') for value in self.values)
        counts = tuple(tuple(int(count) for count in row) for row in self.counts)
        totals = tuple(int(total) for total in self.totals)
        contexts = self.contexts
        if type(contexts) is not int or not 1 <= contexts <= MAX_CONTEXTS:
            raise ValueError('invalid context count')
        if any(left >= right for left, right in zip(values, values[1:])):
            raise ValueError('feature values must be distinct and ascending')
        if len(counts) != len(values) or any(len(row) != contexts for row in counts):
            raise ValueError('calibration counts do not match values and contexts')
        if any(type(count) is not int or count < 0 for row in counts for count in row):
            raise ValueError('calibration counts must be nonnegative integers')
        if len(totals) != contexts or any(type(total) is not int or total < 0 for total in totals):
            raise ValueError('calibration totals must match contexts')
        recomputed = tuple(sum(row[c] for row in counts) for c in range(contexts))
        if recomputed != totals:
            raise ValueError('calibration totals disagree with counts')
        object.__setattr__(self, 'values', values)
        object.__setattr__(self, 'counts', counts)
        object.__setattr__(self, 'totals', totals)

    @property
    def distinct(self):
        return len(self.values)

    @property
    def total(self):
        return sum(self.totals)

    def multiplicities(self):
        return tuple(sum(row) for row in self.counts)


def aggregate_samples(sequences, context_count):
    """Reduce station-ordered ``(features, contexts)`` streams to a histogram."""
    if type(context_count) is not int or not 1 <= context_count <= MAX_CONTEXTS:
        raise ValueError('invalid context count')
    rows = {}
    totals = [0] * context_count
    for item in sequences:
        try:
            features, contexts = item
        except (TypeError, ValueError):
            raise ValueError('calibration input must offer (features, contexts) pairs') from None
        for feature, context in zip_longest(features, contexts, fillvalue=_MISSING):
            if feature is _MISSING or context is _MISSING:
                raise ValueError('unpaired calibration feature and context')
            if type(context) is not int or not 0 <= context < context_count:
                raise ValueError('calibration context outside model')
            value = _number(feature, 'feature')
            row = rows.get(value)
            if row is None:
                rows[value] = row = [0] * context_count
            row[context] += 1
            totals[context] += 1
    values = tuple(sorted(rows))
    return Samples(values, tuple(tuple(rows[value]) for value in values), tuple(totals), context_count)


@dataclass(frozen=True, slots=True)
class Quantizer:
    """Shared ordered intervals with one reconstruction value per interval."""

    thresholds: tuple
    reconstruction: tuple

    def __post_init__(self):
        thresholds = tuple(_number(x, 'threshold') for x in self.thresholds)
        reconstruction = tuple(_number(x, 'reconstruction value') for x in self.reconstruction)
        if not reconstruction or len(thresholds) != len(reconstruction) - 1:
            raise ValueError('quantizer needs one reconstruction value per interval')
        if any(left >= right for left, right in zip(thresholds, thresholds[1:])):
            raise ValueError('quantizer thresholds must increase')
        if not -float('inf') < reconstruction[0] < float('inf'):
            raise ValueError('reconstruction value must be finite')
        edges = (float('-inf'), *thresholds, float('inf'))
        for index, value in enumerate(reconstruction):
            if not edges[index] <= value <= edges[index + 1]:
                raise ValueError('reconstruction value outside its interval')
        object.__setattr__(self, 'thresholds', thresholds)
        object.__setattr__(self, 'reconstruction', reconstruction)

    @property
    def codewords(self):
        return len(self.reconstruction)

    def encode(self, feature):
        """Map one finite feature to its ordered integer codeword."""
        return bisect_right(self.thresholds, _number(feature, 'feature'))

    def decode(self, codeword):
        """Map one integer codeword back to its reconstruction value."""
        if type(codeword) is not int or not 0 <= codeword < self.codewords:
            raise ValueError('codeword outside quantizer')
        return self.reconstruction[codeword]

    def encode_stream(self, features):
        return tuple(self.encode(feature) for feature in features)

    def decode_stream(self, codewords):
        return tuple(self.decode(codeword) for codeword in codewords)


def quantizer_from_samples(codewords, weight, samples):
    """Exact minimiser of whole-batch SSE + weight * conditional entropy.

    The conditional code length is the empirical entropy of codewords given
    each context, in bits.  Because the entropy decomposes over codeword bins,
    `sum_c n_c log(n_c) - sum_{c,k} n_ck log(n_ck)`, only the second term
    depends on the partition; the first is a fixed offset.
    """
    if type(codewords) is not int or not 1 <= codewords <= MAX_TOTAL:
        raise ValueError('codeword count outside limit')
    if not isinstance(samples, Samples):
        raise ValueError('samples must be a Samples instance')
    weight = _weight(weight)
    unique = samples.distinct
    if not unique:
        raise ValueError('quantization needs calibration samples')
    if codewords > unique:
        raise ValueError('codeword count exceeds distinct calibration values')
    if unique > 1 << 16:
        raise ValueError('too many distinct calibration values')
    if samples.contexts > MAX_CONTEXTS or samples.contexts * codewords > MAX_MODEL_CELLS:
        raise ValueError('frequency table exceeds model cell limit')

    values = samples.values
    multiplicity = samples.multiplicities()
    sparse = tuple(tuple((context, count) for context, count in enumerate(row) if count)
                   for row in samples.counts)

    # Bin [i, j) squared error is sum(w*v^2) - (sum(w*v))^2 / sum(w), which
    # updates in O(1); the entropy penalty updates in O(distinct contexts per
    # value).  Candidate costs are evaluated directly, yielding the global
    # optimum rather than a greedy heuristic.
    infinity = float('inf')
    previous = [infinity] * (unique + 1)
    previous[0] = 0.0
    parents = [None] * (codewords + 1)
    log2_local = log2
    for k in range(1, codewords + 1):
        current = [infinity] * (unique + 1)
        choice = [-1] * (unique + 1)
        floor = k - 1
        for stop in range(k, unique + 1):
            best = infinity
            best_start = -1
            weight_sum = 0
            weighted_sum = 0.0
            square_sum = 0.0
            log_sum = 0.0
            context_counts = {}
            get = context_counts.get
            for start in range(stop - 1, floor - 1, -1):
                value = values[start]
                row_weight = multiplicity[start]
                weight_sum += row_weight
                weighted_sum += value * row_weight
                square_sum += value * value * row_weight
                for context, count in sparse[start]:
                    old = get(context, 0)
                    new = old + count
                    context_counts[context] = new
                    log_sum += (new * log2_local(new)
                                - (old * log2_local(old) if old else 0.0))
                candidate = (previous[start]
                             + square_sum - weighted_sum * weighted_sum / weight_sum
                             - weight * log_sum)
                if candidate < best:
                    best = candidate
                    best_start = start
            current[stop] = best
            choice[stop] = best_start
        parents[k] = choice
        previous = current

    groups = []
    stop = unique
    for k in range(codewords, 0, -1):
        start = parents[k][stop]
        if start < 0:
            raise ValueError('calibration cannot form the requested codewords')
        groups.append((start, stop))
        stop = start
    groups.reverse()

    reconstruction = []
    for start, stop in groups:
        total = sum(multiplicity[start:stop])
        weighted = sum(values[index] * multiplicity[index] for index in range(start, stop))
        reconstruction.append(weighted / total)
    thresholds = []
    for index in range(codewords - 1):
        lower = values[groups[index][1] - 1]
        upper = values[groups[index + 1][0]]
        middle = lower / 2 + upper / 2
        # The rounded midpoint must still separate the adjacent groups: with
        # very close neighbours the mean can collapse onto the lower value.
        if not lower < middle <= upper:
            middle = nextafter(lower, upper)
        thresholds.append(middle)
    return Quantizer(tuple(thresholds), tuple(reconstruction))


def learn_quantizer(codewords, context_count, sequences, *, weight):
    """Learn one shared ordered quantizer from every station's calibration data."""
    samples = aggregate_samples(sequences, context_count)
    return quantizer_from_samples(codewords, weight, samples)


def codeword_counts(samples, thresholds):
    """Per-context codeword multiplicities induced by ordered thresholds."""
    if not isinstance(samples, Samples):
        raise ValueError('samples must be a Samples instance')
    thresholds = tuple(_number(threshold, 'threshold') for threshold in thresholds)
    table = [[0] * (len(thresholds) + 1) for _ in range(samples.contexts)]
    for value, row in zip(samples.values, samples.counts):
        codeword = bisect_right(thresholds, value)
        for context, count in enumerate(row):
            if count:
                table[context][codeword] += count
    return tuple(tuple(row) for row in table)


def _conditional_entropy_bits(samples, quantizer):
    codewords = quantizer.codewords
    table = [[0] * codewords for _ in range(samples.contexts)]
    for value, row in zip(samples.values, samples.counts):
        codeword = bisect_right(quantizer.thresholds, value)
        for context, count in enumerate(row):
            if count:
                table[context][codeword] += count
    bits = 0.0
    for context, total in enumerate(samples.totals):
        if not total:
            continue
        bits += total * log2(total)
        bits -= sum(count * log2(count) for count in table[context] if count)
    return bits


def conditional_entropy_bits(samples, quantizer):
    """Empirical conditional code length, in bits, for a trained quantizer."""
    if not isinstance(samples, Samples):
        raise ValueError('samples must be a Samples instance')
    if not isinstance(quantizer, Quantizer):
        raise ValueError('quantizer must be a Quantizer')
    return _conditional_entropy_bits(samples, quantizer)


def quantization_cost_from_samples(weight, quantizer, samples):
    """Whole-batch SSE plus weight times empirical conditional entropy."""
    if not isinstance(quantizer, Quantizer):
        raise ValueError('quantizer must be a Quantizer')
    if not isinstance(samples, Samples):
        raise ValueError('samples must be a Samples instance')
    weight = _weight(weight)
    squared_error = 0.0
    for value, row in zip(samples.values, samples.counts):
        difference = value - quantizer.reconstruction[bisect_right(quantizer.thresholds, value)]
        squared_error += difference * difference * sum(row)
    return squared_error + weight * _conditional_entropy_bits(samples, quantizer)


def quantization_cost(quantizer, context_count, sequences, *, weight):
    """Evaluate a quantizer on station-ordered calibration data."""
    samples = aggregate_samples(sequences, context_count)
    return quantization_cost_from_samples(weight, quantizer, samples)
