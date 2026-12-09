"""Posterior expected phrase frequencies under a phrase distribution.

For a frame ``x`` and a positive phrase distribution ``theta``, every legal
segmentation has probability proportional to the product of its phrase
probabilities.  A log-space forward/backward pass gives the posterior
probability of each phrase edge ``[i, j)``; summing those edge posteriors
yields the expected occurrence count of every phrase.
"""
import math

NEG_INF = float('-inf')


def logaddexp(a, b):
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    largest = a if a >= b else b
    return largest + math.log(math.exp(a - largest) + math.exp(b - largest))


def frame_edges(frame, vocabulary):
    """Return ``(outgoing, incoming)`` edge lists for one raw frame.

    ``outgoing[i]`` holds ``(j, phrase_id)`` for phrases matching
    ``frame[i:j]``; ``incoming[j]`` holds ``(i, phrase_id)``.
    """
    x = tuple(frame)
    n = len(x)
    outgoing = [[] for _ in range(n)]
    incoming = [[] for _ in range(n + 1)]
    span_index = vocabulary.index
    for i in range(n):
        for length in vocabulary.lengths:
            j = i + length
            if j > n:
                break
            phrase_id = span_index.get(x[i:j])
            if phrase_id is not None:
                outgoing[i].append((j, phrase_id))
                incoming[j].append((i, phrase_id))
    return outgoing, incoming


def expected_counts(frames, probabilities, vocabulary):
    """Sum posterior expected phrase counts over all frames."""
    k = vocabulary.phrase_count
    probabilities = tuple(probabilities)
    if len(probabilities) != k:
        raise ValueError('probability vector length must match the vocabulary')
    if any(type(p) is bool or not isinstance(p, (int, float)) or not math.isfinite(p) or p <= 0
           for p in probabilities):
        raise ValueError('every phrase probability must be strictly positive')
    log_prob = [math.log(p) for p in probabilities]
    totals = [0.0] * k
    for raw_frame in frames:
        frame = vocabulary.check_frame(raw_frame)
        n = len(frame)
        if n == 0:
            continue
        outgoing, incoming = frame_edges(frame, vocabulary)

        forward = [NEG_INF] * (n + 1)
        forward[0] = 0.0
        for j in range(1, n + 1):
            score = NEG_INF
            for i, phrase_id in incoming[j]:
                score = logaddexp(score, forward[i] + log_prob[phrase_id])
            forward[j] = score
        normalization = forward[n]
        if normalization == NEG_INF:
            raise ValueError('frame has no legal segmentation')

        backward = [NEG_INF] * (n + 1)
        backward[n] = 0.0
        for i in range(n - 1, -1, -1):
            score = NEG_INF
            for j, phrase_id in outgoing[i]:
                score = logaddexp(score, log_prob[phrase_id] + backward[j])
            backward[i] = score
        if backward[0] != normalization:
            # Numerical guard; with positive probabilities this cannot differ.
            normalization = backward[0]

        for i in range(n):
            forward_i = forward[i]
            for j, phrase_id in outgoing[i]:
                log_posterior = forward_i + log_prob[phrase_id] + backward[j] - normalization
                if log_posterior > -745.0:  # exp underflow guard for tiny edges
                    totals[phrase_id] += math.exp(log_posterior)
    return tuple(totals)


def posterior_expected_counts(frames, model):
    """Convenience wrapper: posterior expected counts for a :class:`PhraseModel`."""
    return expected_counts(frames, model.probabilities, model.vocabulary)
