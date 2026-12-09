"""Dirichlet–multinomial candidates and batch likelihood selection.

The count archive treats every complete group count vector as one draw from a
Dirichlet–multinomial distribution.  Candidates are ordered; :func:`select_model`
uses a strict improvement test so the first candidate wins an exact tie.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction
from numbers import Real
from typing import Any, Iterable, Sequence

from .alphabet import Alphabet

Number = int | float | Fraction | Decimal


def _positive_number(value: Any, *, name: str = 'alpha') -> Number:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction, Decimal)):
        raise ValueError(f'{name} must be a positive number')
    if isinstance(value, float):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f'{name} must be positive and finite')
    elif isinstance(value, Decimal):
        if not value.is_finite() or value <= 0:
            raise ValueError(f'{name} must be positive and finite')
    elif value <= 0:
        raise ValueError(f'{name} must be positive')
    return value


def normalize_alpha(alpha: Sequence[Any], *, alphabet_size: int | None = None) -> tuple[Number, ...]:
    try:
        values = tuple(alpha)
    except TypeError as exc:
        raise ValueError('Dirichlet alpha must be a sequence') from exc
    if not values:
        raise ValueError('Dirichlet alpha must cover at least one symbol')
    if alphabet_size is not None and len(values) != alphabet_size:
        raise ValueError('Dirichlet alpha length does not match alphabet size')
    normalized = []
    for value in values:
        value = _positive_number(value)
        # Integer-valued floating parameters are the same candidate as their
        # integer form and can use the exact combinatorial codec path.
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        elif isinstance(value, Fraction) and value.denominator == 1:
            value = value.numerator
        elif isinstance(value, Decimal) and value == value.to_integral_value():
            value = int(value)
        normalized.append(value)
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class DirichletCandidate:
    """A named or unnamed Dirichlet concentration vector."""

    alpha: tuple[Number, ...]
    name: str | None = None

    def __post_init__(self) -> None:
        alpha = normalize_alpha(self.alpha)
        if self.name is not None and not isinstance(self.name, str):
            raise ValueError('candidate name must be a string or None')
        object.__setattr__(self, 'alpha', alpha)

    @property
    def total(self) -> Number:
        return sum(self.alpha)

    def log_probability(self, counts: Sequence[int]) -> float:
        """DM log probability for one complete group under this candidate."""

        return dirichlet_multinomial_log_likelihood(counts, self)

    log_likelihood = log_probability

    def probability(self, counts: Sequence[int]) -> float:
        return math.exp(self.log_probability(counts))

    def exact_probability(self, counts: Sequence[int]) -> Fraction:
        return exact_dm_probability(counts, self)


# Domain-style names for the same candidate model.
DirichletMultinomial = DirichletCandidate
DirichletMultinomialModel = DirichletCandidate
DirichletMultinomialCandidate = DirichletCandidate


@dataclass(frozen=True, slots=True)
class ModelSelection:
    """The result of ordered candidate selection."""

    candidates: tuple[DirichletCandidate, ...]
    index: int
    scores: tuple[float, ...] = ()
    log_likelihood: float = 0.0

    def __post_init__(self) -> None:
        if not self.candidates or not 0 <= self.index < len(self.candidates):
            raise ValueError('selected candidate index is outside candidate order')
        if self.scores and len(self.scores) != len(self.candidates):
            raise ValueError('score count does not match candidate count')

    @property
    def candidate(self) -> DirichletCandidate:
        return self.candidates[self.index]

    @property
    def alpha(self) -> tuple[Number, ...]:
        return self.candidate.alpha

    @property
    def name(self) -> str | None:
        return self.candidate.name

    def __iter__(self):
        # Convenience for ``index, selection = ...`` style callers.
        return iter((self.index, self.candidate))


def as_candidate(candidate: Any) -> DirichletCandidate:
    if isinstance(candidate, DirichletCandidate):
        return candidate
    if isinstance(candidate, ModelSelection):
        return candidate.candidate
    if isinstance(candidate, (str, bytes)):
        raise ValueError('candidate must be an alpha sequence or DirichletCandidate')
    if isinstance(candidate, Sequence):
        # A bare numeric sequence is one alpha vector.  A sequence of candidate
        # specs is normalized by :func:`normalize_candidates`.
        if candidate and all(isinstance(x, (int, float, Fraction, Decimal)) and not isinstance(x, bool)
                             for x in candidate):
            return DirichletCandidate(tuple(candidate))
        return DirichletCandidate(normalize_alpha(candidate))
    raise ValueError('invalid Dirichlet candidate')


def normalize_candidates(candidates: Iterable[Any]) -> tuple[DirichletCandidate, ...]:
    if isinstance(candidates, ModelSelection):
        return candidates.candidates
    if isinstance(candidates, DirichletCandidate):
        return (candidates,)
    if isinstance(candidates, (str, bytes)):
        raise ValueError('candidates must be an ordered sequence')
    try:
        raw = tuple(candidates)
    except TypeError as exc:
        raise ValueError('candidates must be an ordered sequence') from exc
    if not raw:
        raise ValueError('at least one Dirichlet candidate is required')

    # A single bare alpha tuple such as (1, 2, 3) is one candidate, not three
    # scalar candidates.
    if len(raw) and all(isinstance(x, (int, float, Fraction, Decimal)) and not isinstance(x, bool)
                         for x in raw):
        return (DirichletCandidate(raw),)

    result = []
    for item in raw:
        if isinstance(item, DirichletCandidate):
            result.append(item)
        elif isinstance(item, ModelSelection):
            result.extend(item.candidates)
        elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
            result.append(DirichletCandidate(tuple(item)))
        else:
            raise ValueError('each candidate must be an alpha sequence or DirichletCandidate')
    if not result:
        raise ValueError('at least one Dirichlet candidate is required')
    return tuple(result)


def _count_vector(counts: Any, alphabet_size: int | None = None) -> tuple[int, ...]:
    if isinstance(counts, Alphabet):  # pragma: no cover - defensive
        raise TypeError('alphabet is not a count vector')
    if isinstance(counts, (str, bytes)):
        raise ValueError('counts must be a sequence of nonnegative integers')
    try:
        values = tuple(counts)
    except TypeError as exc:
        raise ValueError('counts must be a sequence of nonnegative integers') from exc
    if not values:
        raise ValueError('a group count vector cannot be empty')
    if alphabet_size is not None and len(values) != alphabet_size:
        raise ValueError('group count length does not match alphabet size')
    for value in values:
        if type(value) is not int or value < 0:
            raise ValueError('group counts must be nonnegative integers')
    return values


def dirichlet_multinomial_log_likelihood(
    counts: Sequence[int],
    alpha: Sequence[Number] | DirichletCandidate,
) -> float:
    """Return ``log P(counts | alpha)`` for one complete group."""

    candidate = as_candidate(alpha) if not isinstance(alpha, DirichletCandidate) else alpha
    n = _count_vector(counts, len(candidate.alpha))
    a = candidate.alpha
    total_n = sum(n)
    total_alpha = sum(a)
    try:
        score = (
            math.lgamma(total_n + 1)
            + math.lgamma(float(total_alpha))
            - math.lgamma(float(total_alpha) + total_n)
        )
        for ni, ai in zip(n, a, strict=True):
            score += (
                math.lgamma(float(ai) + ni)
                - math.lgamma(float(ai))
                - math.lgamma(ni + 1)
            )
    except (ValueError, OverflowError) as exc:
        raise ValueError('invalid Dirichlet–multinomial parameters') from exc
    return score


# Descriptive alias used by callers that think in terms of probability mass.
dm_log_probability = dirichlet_multinomial_log_likelihood


def joint_log_likelihood(candidates: Iterable[Any], groups: Iterable[Any]) -> float | tuple[float, ...]:
    """Joint log likelihood over all complete groups.

    A single candidate specification returns one scalar.  An ordered candidate
    sequence returns one score in candidate order.
    """

    normalized_candidates = normalize_candidates(candidates)
    normalized_groups = _normalize_groups(groups)
    scores = candidate_scores(normalized_candidates, normalized_groups)
    if len(normalized_candidates) == 1:
        return scores[0]
    return scores


def _normalize_groups(groups: Iterable[Any]) -> tuple[Any, ...]:
    if hasattr(groups, 'counts') and not isinstance(groups, type):
        return (groups,)
    if (
        isinstance(groups, Sequence)
        and not isinstance(groups, (str, bytes, DirichletCandidate))
        and bool(groups)
        and all(type(value) is int for value in groups)
    ):
        # A single bare count vector is one complete group.
        return (_count_vector(groups),)
    result = []
    for group in groups:
        if hasattr(group, 'counts') and not isinstance(group, type):
            result.append(group)
        else:
            result.append(_count_vector(group))
    return tuple(result)


def candidate_scores(candidates: Iterable[Any], groups: Iterable[Any]) -> tuple[float, ...]:
    normalized_candidates = normalize_candidates(candidates)
    normalized_groups = _normalize_groups(groups)
    scores = []
    for candidate in normalized_candidates:
        score = 0.0
        for group in normalized_groups:
            counts = group.counts if hasattr(group, 'counts') else group
            score += dirichlet_multinomial_log_likelihood(counts, candidate)
        scores.append(score)
    return tuple(scores)


def select_dirichlet_model(
    candidates: Iterable[Any],
    groups: Iterable[Any],
) -> ModelSelection:
    """Select the highest joint-likelihood candidate in caller order.

    Iteration uses a strict ``>`` update.  Therefore equal scores leave the
    earlier candidate selected, exactly as required.
    """

    normalized_candidates = normalize_candidates(candidates)
    normalized_groups = _normalize_groups(groups)
    if not normalized_groups:
        raise ValueError('at least one complete group frequency vector is required')

    scores = candidate_scores(normalized_candidates, normalized_groups)
    best_index = 0
    best_score = scores[0]
    for index in range(1, len(scores)):
        if scores[index] > best_score:
            best_index = index
            best_score = scores[index]
    return ModelSelection(
        candidates=normalized_candidates,
        index=best_index,
        scores=scores,
        log_likelihood=best_score,
    )


# Short and explicitly named aliases.
select_candidate = select_dirichlet_model
select_model = select_dirichlet_model
choose_dirichlet_model = select_dirichlet_model
choose_model = select_dirichlet_model
select_best_model = select_dirichlet_model
select_best_candidate = select_dirichlet_model
choose_best_candidate = select_dirichlet_model
select_dirichlet_candidate = select_dirichlet_model
calculate_joint_log_likelihood = joint_log_likelihood
score_dirichlet_candidates = candidate_scores


def dm_probability(counts: Sequence[int], alpha: Sequence[Number] | DirichletCandidate) -> float:
    """Exponentiated DM probability; may underflow for very large batches."""

    return math.exp(dirichlet_multinomial_log_likelihood(counts, alpha))


def exact_dm_probability(counts: Sequence[int], alpha: Sequence[int] | DirichletCandidate) -> Fraction:
    """Exact rational DM probability when all alpha parameters are integers."""

    candidate = as_candidate(alpha) if not isinstance(alpha, DirichletCandidate) else alpha
    if any(type(x) is not int for x in candidate.alpha):
        raise ValueError('exact probability requires integer Dirichlet alpha')
    n = _count_vector(counts, len(candidate.alpha))
    a = candidate.alpha
    total_n = sum(n)
    total_a = sum(a)
    probability = Fraction(
        math.factorial(total_n) * math.factorial(total_a - 1),
        math.factorial(total_n + total_a - 1),
    )
    for ni, ai in zip(n, a, strict=True):
        probability *= Fraction(
            math.factorial(ni + ai - 1),
            math.factorial(ai - 1) * math.factorial(ni),
        )
    return probability
