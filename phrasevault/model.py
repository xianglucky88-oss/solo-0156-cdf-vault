"""Shared phrase model: positive distribution over a fixed phrase vocabulary.

A :class:`PhraseModel` keeps two coordinated views of the same fitted
distribution:

* ``weights`` are the full-precision posterior expected frequencies plus the
  caller pseudocount (the exact quantities named in the task);
* ``frequencies`` are those weights quantized at the caller-specified integer
  ``precision`` (every phrase positive, sum equal to precision) and are the
  artifact serialized into archives.

``probabilities`` is the normalized full-precision distribution used by the
posterior and Viterbi routines.  Models unpacked from a wire archive only
carry the integer frequencies, so their weights are the frequencies
themselves.
"""
from dataclasses import dataclass, field

from .precision import normalize_weights, quantize_frequencies


@dataclass(frozen=True, slots=True)
class PhraseModel:
    vocabulary: object
    frequencies: tuple
    precision: object
    pseudocount: float = 1.0
    weights: tuple = field(default=None, compare=False, repr=False)
    iterations: int = 0
    converged: bool = True

    def __post_init__(self):
        k = self.vocabulary.phrase_count
        frequencies = tuple(self.frequencies)
        if len(frequencies) != k:
            raise ValueError('frequency table must cover every phrase')
        if self.precision is None:
            if any(type(f) is bool or not isinstance(f, (int, float)) or f <= 0 for f in frequencies):
                raise ValueError('frequencies must be strictly positive')
            object.__setattr__(self, 'frequencies', tuple(float(f) for f in frequencies))
            weights = tuple(self.weights) if self.weights is not None else self.frequencies
            if len(weights) != k or any(w <= 0 for w in weights):
                raise ValueError('model weights must be positive')
            object.__setattr__(self, 'weights', tuple(float(w) for w in weights))
        else:
            if type(self.precision) is not int or self.precision < k:
                raise ValueError('precision cannot cover the phrase vocabulary')
            if any(type(f) is not int or f <= 0 for f in frequencies) or sum(frequencies) != self.precision:
                raise ValueError('integer frequencies must be positive and sum to precision')
            if self.weights is None:
                object.__setattr__(self, 'weights', tuple(float(f) for f in frequencies))
            else:
                weights = tuple(self.weights)
                if len(weights) != k or any(type(w) is bool or not isinstance(w, (int, float))
                                             or w <= 0 for w in weights):
                    raise ValueError('model weights must be strictly positive numbers')
                object.__setattr__(self, 'weights', tuple(weights))
        if type(self.pseudocount) is not int and not isinstance(self.pseudocount, float):
            raise ValueError('pseudocount must be a number')
        if self.pseudocount <= 0:
            raise ValueError('pseudocount must be strictly positive')

    @property
    def probabilities(self):
        return normalize_weights(self.weights)

    @property
    def quantized_probabilities(self):
        if self.precision is None:
            return self.probabilities
        return tuple(f / self.precision for f in self.frequencies)

    def probability(self, phrase_id):
        return self.probabilities[phrase_id]

    def precision_view(self):
        """Return the integer-frequency table as its own model."""
        return PhraseModel(self.vocabulary, self.frequencies, self.precision,
                           self.pseudocount, weights=tuple(self.frequencies),
                           iterations=self.iterations, converged=self.converged)


def build_model(vocabulary, weights, precision, pseudocount, *, iterations=0, converged=True):
    """Construct a model from smoothed frequency weights at caller precision."""
    weights = tuple(weights)
    if precision is None:
        frequencies = weights
    else:
        frequencies = quantize_frequencies(weights, precision)
    return PhraseModel(vocabulary, frequencies, precision, pseudocount,
                       weights=weights, iterations=iterations, converged=converged)


def coerce_initial_probabilities(initial, vocabulary):
    """Coerce the caller-given initial model to a positive probability tuple.

    Accepted forms:

    * a :class:`PhraseModel` (its full-precision distribution);
    * a sequence of positive weights/probabilities aligned with phrase order;
    * a mapping from phrase tuples (or phrase ids) to positive weights.
    """
    k = vocabulary.phrase_count
    if isinstance(initial, PhraseModel):
        if initial.vocabulary is not vocabulary and initial.vocabulary.phrases != vocabulary.phrases:
            raise ValueError('initial model uses a different phrase vocabulary')
        probs = initial.probabilities
        if len(probs) != k or any(p <= 0 for p in probs):
            raise ValueError('initial model must assign every phrase positive probability')
        return probs
    if isinstance(initial, dict):
        weights = [0.0] * k
        for key, value in initial.items():
            if isinstance(key, int) and not isinstance(key, bool):
                phrase_id = key
                if not 0 <= phrase_id < k:
                    raise ValueError('initial mapping has phrase id outside vocabulary')
            elif isinstance(key, tuple):
                try:
                    phrase_id = vocabulary.phrase_id(key)
                except KeyError:
                    raise ValueError('initial mapping names a phrase outside the vocabulary')
            else:
                raise ValueError('initial mapping keys must be phrase tuples or ids')
            if type(value) is bool or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError('initial probabilities must all be positive')
            weights[phrase_id] = float(value)
        if any(w <= 0 for w in weights):
            raise ValueError('initial model must give every phrase a positive probability')
        return normalize_weights(weights)
    if isinstance(initial, (tuple, list)):
        if len(initial) != k:
            raise ValueError('initial model length must match the phrase vocabulary')
        weights = []
        for value in initial:
            if type(value) is bool or not isinstance(value, (int, float)) or value <= 0:
                raise ValueError('initial model must give every phrase a positive probability')
            weights.append(float(value))
        return normalize_weights(weights)
    raise ValueError('initial model must be a PhraseModel, a sequence, or a mapping')
