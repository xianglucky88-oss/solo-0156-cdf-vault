"""Exact arithmetic coding for one whole count combination.

The Dirichlet–multinomial probability of a count vector factorizes into
beta-binomial conditional choices, one for all but the final alphabet symbol.
This module codes those conditional choices with exact rational interval
boundaries.  The resulting bit stream is therefore driven by the selected
model's probability for the entire combination rather than by an arbitrary
symbol ordering.
"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from fractions import Fraction
from typing import Any, Sequence

from .bit_reader import BitReader
from .bit_writer import BitWriter
from .dirichlet import DirichletCandidate, as_candidate, dirichlet_multinomial_log_likelihood, normalize_alpha
from .group_counts import as_count_vector

getcontext().prec = 70


class CountCode(tuple):
    """``(bits, payload)`` code for a count combination."""

    def __new__(cls, bits: int, payload: bytes):
        return super().__new__(cls, (bits, bytes(payload)))

    @property
    def bits(self) -> int:
        return self[0]

    @property
    def payload(self) -> bytes:
        return self[1]


def _ratio(numerator: Any, denominator: Any) -> Fraction:
    if not isinstance(numerator, Fraction):
        numerator = Fraction(numerator)
    if not isinstance(denominator, Fraction):
        denominator = Fraction(denominator)
    return numerator / denominator


def _integer_conditional_weights(remaining: int, alpha_k: int, tail_sum: int) -> tuple[int, ...]:
    # Common factors of the beta-binomial mass are omitted.  The retained
    # integer weights are exactly proportional to every possible m mass.
    # Adjacent weights follow:
    #   w(m+1) / w(m) = (R-m)(m+a) / ((m+1)(R-m+c-1))
    from math import factorial

    later_tail = tail_sum - alpha_k
    first = factorial(alpha_k - 1) * factorial(remaining + later_tail - 1)
    weights = [first]
    current = first
    for m in range(remaining):
        denominator = (m + 1) * (remaining - m + later_tail - 1)
        numerator = current * (remaining - m) * (m + alpha_k)
        current = numerator // denominator
        weights.append(current)
    return tuple(weights)


def _real_conditional_weights(
    remaining: int,
    alpha_k: float | Fraction | Decimal,
    tail_sum: float | Fraction | Decimal,
) -> tuple[Fraction, ...]:
    a = float(alpha_k)
    b = float(tail_sum)
    logs = []
    for m in range(remaining + 1):
        logs.append(
            math.lgamma(remaining + 1)
            - math.lgamma(m + 1)
            - math.lgamma(remaining - m + 1)
            + math.lgamma(a + m)
            + math.lgamma(b - a + remaining - m)
            - math.lgamma(b + remaining)
            + math.lgamma(b)
            - math.lgamma(a)
            - math.lgamma(b - a)
        )
    maximum = max(logs)
    weights = []
    for log_weight in logs:
        try:
            value = Decimal(repr(log_weight - maximum)).exp()
            weights.append(Fraction(value))
        except Exception:
            relative = math.exp(log_weight - maximum)
            weights.append(Fraction(relative) if relative > 0.0 else Fraction(1, 10**1000))
    return tuple(weights)


def conditional_weights(
    remaining: int,
    alpha: Sequence[Any],
    k: int,
) -> tuple[Any, ...]:
    """Return proportional CDF weights for ``counts[k]`` given earlier counts."""

    if type(remaining) is not int or remaining < 0:
        raise ValueError('remaining group total must be a nonnegative integer')
    tail = tuple(alpha[k:])
    if all(type(value) is int for value in tail):
        return _integer_conditional_weights(remaining, tail[0], sum(tail))
    return _real_conditional_weights(remaining, tail[0], sum(tail))


def _dyadic_code(lo: Fraction, hi: Fraction) -> tuple[int, int]:
    if not (0 <= lo < hi <= 1):
        raise ValueError('invalid arithmetic interval')
    width = hi - lo
    ceil_ratio = (width.denominator + width.numerator - 1) // width.numerator
    bits = max(1, (ceil_ratio - 1).bit_length())
    while True:
        scale = 1 << bits
        code = (lo.numerator * scale + lo.denominator - 1) // lo.denominator
        if code * hi.denominator < hi.numerator * scale:
            return bits, code
        bits += 1


def encode_count_combination(
    counts: Sequence[int],
    alpha: Sequence[Any] | DirichletCandidate,
) -> CountCode:
    """Encode one complete count vector using its selected DM conditional law."""

    candidate = as_candidate(alpha)
    alpha_values = candidate.alpha
    n = as_count_vector(counts, len(alpha_values))
    total = sum(n)

    lo = Fraction(0)
    hi = Fraction(1)
    remaining = total

    for k in range(len(alpha_values) - 1):
        m = n[k]
        if remaining == 0:
            if m != 0:
                raise ValueError('count vector total is inconsistent')
            continue
        if not 0 <= m <= remaining:
            raise ValueError('count component exceeds remaining group total')

        weights = conditional_weights(remaining, alpha_values, k)
        weight_total = sum(weights)
        before = sum(weights[:m])
        width = hi - lo
        lower = lo + width * _ratio(before, weight_total)
        upper = lower + width * _ratio(weights[m], weight_total)
        lo, hi = lower, upper
        remaining -= m

    if remaining != n[-1]:
        raise ValueError('count vector total is inconsistent')

    bits, code = _dyadic_code(lo, hi)
    writer = BitWriter()
    for shift in range(bits - 1, -1, -1):
        writer.write((code >> shift) & 1)
    payload, actual_bits = writer.result()
    if actual_bits != bits:  # pragma: no cover - BitWriter invariant
        raise RuntimeError('bit writer length mismatch')
    return CountCode(bits, payload)


# Consistent with encode_payload's ``(payload, bits)`` convention.
def encode_count_payload(counts: Sequence[int], alpha: Sequence[Any] | DirichletCandidate) -> tuple[bytes, int]:
    code = encode_count_combination(counts, alpha)
    return code.payload, code.bits


def decode_count_combination(
    payload: bytes,
    bits: int,
    total: int,
    alpha: Sequence[Any] | DirichletCandidate,
) -> tuple[int, ...]:
    """Decode one count combination and verify its total."""

    candidate = as_candidate(alpha)
    alpha_values = candidate.alpha
    if type(total) is not int or total < 0:
        raise ValueError('invalid group total')
    if type(bits) is not int or bits < 1:
        raise ValueError('invalid count payload bits')

    reader = BitReader(payload, bits)
    code_integer = 0
    for _ in range(bits):
        code_integer = (code_integer << 1) | reader.read()
    code_point = Fraction(code_integer, 1 << bits)

    lo = Fraction(0)
    hi = Fraction(1)
    decoded: list[int] = []
    remaining = total

    for k in range(len(alpha_values) - 1):
        if remaining == 0:
            decoded.append(0)
            continue

        weights = conditional_weights(remaining, alpha_values, k)
        weight_total = sum(weights)
        cumulative = 0
        chosen: int | None = None
        chosen_lo = chosen_hi = None
        for m, weight in enumerate(weights):
            lower = lo + (hi - lo) * _ratio(cumulative, weight_total)
            upper = lo + (hi - lo) * _ratio(cumulative + weight, weight_total)
            if lower <= code_point < upper:
                chosen = m
                chosen_lo, chosen_hi = lower, upper
                break
            cumulative += weight

        if chosen is None or chosen_lo is None or chosen_hi is None:
            raise ValueError('count payload does not match the selected model')
        decoded.append(chosen)
        lo, hi = chosen_lo, chosen_hi
        remaining -= chosen

    decoded.append(remaining)
    result = tuple(decoded)
    if len(result) != len(alpha_values) or sum(result) != total or any(x < 0 for x in result):
        raise ValueError('decoded count combination is inconsistent')
    return result


def expected_count_bits(counts: Sequence[int], alpha: Sequence[Any] | DirichletCandidate) -> float:
    """Negative base-two log probability of the complete combination."""

    return -dirichlet_multinomial_log_likelihood(counts, alpha) / math.log(2.0)


def count_code_efficiency(counts: Sequence[int], alpha: Sequence[Any] | DirichletCandidate, code: CountCode) -> float:
    expected = expected_count_bits(counts, alpha)
    return code.bits - expected


# Plural naming aliases for callers describing a batch operation.
encode_count_combinations = encode_count_combination
decode_count_combinations = decode_count_combination
