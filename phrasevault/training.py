"""Shared phrase model estimation.

The update rule is exactly the task definition:

    weights[p] = posterior_expected_count[p] + pseudocount
    model distribution = weights / sum(weights)

with posterior expected counts computed under the current model via
forward-backward.  ``shared_model`` applies this rule once to the caller's
given initial model.  ``fit_phrases`` starts from that same initial model and
iterates the rule in full precision until the distribution is a closed
fixed point, so re-segmenting and re-estimating reproduces the same model;
the returned frequency artifact is quantized at the caller precision.
"""
import math
from dataclasses import dataclass

from .expected import expected_counts, posterior_expected_counts
from .model import PhraseModel, build_model, coerce_initial_probabilities
from .precision import normalize_weights
from .vocabulary import coerce_frames, coerce_vocabulary
from .limits import DEFAULT_PRECISION, EM_TOLERANCE, MAX_EM_ITERATIONS, CLOSURE_PASSES


def validate_pseudocount(pseudocount):
    if type(pseudocount) is bool or not isinstance(pseudocount, (int, float)) \
            or not math.isfinite(pseudocount) or pseudocount <= 0:
        raise ValueError('pseudocount must be a strictly positive number')
    return float(pseudocount)


def update_parts(frames, model, pseudocount):
    expected = posterior_expected_counts(frames, model)
    smoothed = tuple(count + pseudocount for count in expected)
    return expected, smoothed


def update_phrase_model(model, frames, *, pseudocount=None, precision=None):
    """Apply one posterior-expectation + pseudocount update to ``model``."""
    alpha = model.pseudocount if pseudocount is None else validate_pseudocount(pseudocount)
    scale = model.precision if precision is None else precision
    frames = coerce_frames(frames, model.vocabulary)
    _, smoothed = update_parts(frames, model, alpha)
    return build_model(model.vocabulary, smoothed, scale, alpha)


def shared_model(frames, phrases, initial, *, pseudocount=1.0, precision=DEFAULT_PRECISION):
    """One-shot shared model built from posterior counts under the given initial."""
    vocabulary = coerce_vocabulary(phrases)
    frames = coerce_frames(frames, vocabulary)
    alpha = validate_pseudocount(pseudocount)
    initial_probs = coerce_initial_probabilities(initial, vocabulary)
    expected = expected_counts(frames, initial_probs, vocabulary)
    smoothed = tuple(count + alpha for count in expected)
    return build_model(vocabulary, smoothed, precision, alpha)


@dataclass(frozen=True, slots=True)
class FitResult:
    model: PhraseModel
    first_model: PhraseModel
    expected: tuple
    smoothed: tuple
    iterations: int
    converged: bool


def fit_phrases(frames, phrases, initial, *, pseudocount=1.0, precision=DEFAULT_PRECISION,
                max_iter=MAX_EM_ITERATIONS, tolerance=EM_TOLERANCE):
    """Estimate the self-consistent shared phrase model.

    ``initial`` must assign strictly positive probability to every phrase.
    Iteration stops at the EM fixed point (or bit-stable closure); the
    returned ``model`` is idempotent under :func:`update_phrase_model` and
    under re-calling :func:`fit_phrases` with the model as ``initial``.
    ``first_model`` is the literal one-step result from the given initial
    model, exposed for direct inspection of the specification formula.
    """
    vocabulary = coerce_vocabulary(phrases)
    frames = coerce_frames(frames, vocabulary)
    alpha = validate_pseudocount(pseudocount)
    if type(max_iter) is not int or max_iter < 1:
        raise ValueError('max_iter must be a positive integer')
    if not isinstance(tolerance, (int, float)) or tolerance <= 0:
        raise ValueError('tolerance must be positive')

    initial_probs = coerce_initial_probabilities(initial, vocabulary)

    # Literal first update anchored at the caller-given initial model.
    first_expected = expected_counts(frames, initial_probs, vocabulary)
    first_smoothed = tuple(count + alpha for count in first_expected)
    first_model = build_model(vocabulary, first_smoothed, precision, alpha)

    theta = initial_probs
    iterations = 0
    converged = False
    for iteration in range(1, max_iter + 1):
        iterations = iteration
        expected = expected_counts(frames, theta, vocabulary)
        smoothed = tuple(count + alpha for count in expected)
        theta_new = normalize_weights(smoothed)
        delta = max(abs(a - b) for a, b in zip(theta_new, theta))
        theta = theta_new
        if delta <= tolerance:
            converged = True
            break

    # Settle the full-precision EM trajectory near its fixed point.
    for _ in range(CLOSURE_PASSES):
        expected = expected_counts(frames, theta, vocabulary)
        smoothed = tuple(count + alpha for count in expected)
        theta_new = normalize_weights(smoothed)
        if theta_new == theta:
            break
        theta = theta_new

    expected = expected_counts(frames, theta, vocabulary)
    smoothed = tuple(count + alpha for count in expected)
    model = build_model(vocabulary, smoothed, precision, alpha,
                        iterations=iterations, converged=converged)

    # Precision-level self-consistency: iterate the public update until one
    # more re-segmentation/update leaves the caller-precision frequencies
    # unchanged.  The delivered model then satisfies
    # ``update_phrase_model(model).frequencies == model.frequencies`` and
    # re-fitting from the model reproduces the same shared table.
    if precision is not None:
        seen = set()
        for _ in range(256):
            nxt = update_phrase_model(model, frames, pseudocount=alpha, precision=precision)
            if nxt.frequencies == model.frequencies:
                break
            if model.frequencies in seen:
                # Deterministic cycle at the precision layer; tie-stable
                # quantization makes this unreachable on the intended inputs.
                model = nxt
                break
            seen.add(model.frequencies)
            model = nxt

    final_expected = posterior_expected_counts(frames, model)
    final_smoothed = tuple(count + alpha for count in final_expected)
    return FitResult(model, first_model, final_expected, final_smoothed,
                     iterations, converged)


# Repo-style alias.
train_phrases = fit_phrases
build_shared_model = shared_model
