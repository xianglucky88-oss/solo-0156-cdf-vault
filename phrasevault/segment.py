"""Highest-probability legal segmentation (Viterbi) and brute-force checks."""
import math
from dataclasses import dataclass

from .expected import NEG_INF, frame_edges


@dataclass(frozen=True, slots=True)
class Segmentation:
    frame: tuple
    phrase_ids: tuple
    phrases: tuple
    log_probability: float
    probability: float

    @property
    def phrase_count(self):
        return len(self.phrase_ids)

    def reconstruct(self):
        """Concatenate the segmented phrases back into the original symbol string."""
        result = []
        for phrase in self.phrases:
            result.extend(phrase)
        return tuple(result)


def best_segmentation(frame, model):
    """Return the unique-by-deterministic-tie-break maximum-probability cut.

    DP state ``dp[j]`` is the best log-probability of segmenting the prefix
    ``frame[:j]``.  Transitions are relaxed in increasing start position and
    phrase-id order; an update happens only on a strictly better score, so
    equal-score paths keep the deterministic first winner.  All probabilities
    are positive because the initial/fitted model assigns every phrase
    positive mass and singleton phrases cover the alphabet.
    """
    vocabulary = model.vocabulary
    x = vocabulary.check_frame(frame)
    n = len(x)
    log_prob = [math.log(p) for p in model.probabilities]
    outgoing, _ = frame_edges(x, vocabulary)

    dp = [NEG_INF] * (n + 1)
    dp[0] = 0.0
    back = [None] * (n + 1)
    for i in range(n):
        if dp[i] == NEG_INF:
            continue
        for j, phrase_id in sorted(outgoing[i], key=lambda edge: edge[1]):
            candidate = dp[i] + log_prob[phrase_id]
            if candidate > dp[j]:
                dp[j] = candidate
                back[j] = (i, phrase_id)
    if dp[n] == NEG_INF:
        raise ValueError('frame has no legal segmentation')

    phrase_ids = []
    position = n
    while position > 0:
        predecessor = back[position]
        if predecessor is None:
            raise ValueError('segmentation reconstruction failed')
        start, phrase_id = predecessor
        phrase_ids.append(phrase_id)
        position = start
    phrase_ids = tuple(reversed(phrase_ids))
    phrases = tuple(vocabulary.phrases[phrase_id] for phrase_id in phrase_ids)
    segmentation = Segmentation(x, phrase_ids, phrases, dp[n], math.exp(dp[n]))
    if segmentation.reconstruct() != x:
        raise ValueError('segmentation is not a legal cover of the frame')
    return segmentation


def segment_frame(frame, model):
    return best_segmentation(frame, model)


def segment_all(frames, model):
    return tuple(best_segmentation(frame, model) for frame in frames)


def enumerate_segmentations(frame, vocabulary):
    """Yield ``(phrase_ids, log_probability)`` for every legal cut (test aid)."""
    x = vocabulary.check_frame(frame)
    n = len(x)
    span_index = vocabulary.index
    lengths = vocabulary.lengths

    def recurse(position, ids):
        if position == n:
            yield tuple(ids)
            return
        for length in lengths:
            end = position + length
            if end > n:
                break
            phrase_id = span_index.get(x[position:end])
            if phrase_id is not None:
                ids.append(phrase_id)
                yield from recurse(end, ids)
                ids.pop()

    yield from recurse(0, [])


def best_segmentation_by_enumeration(frame, model):
    """Brute-force optimum used by the verification suite."""
    vocabulary = model.vocabulary
    x = vocabulary.check_frame(frame)
    log_prob = [math.log(p) for p in model.probabilities]
    best_log = NEG_INF
    best_ids = None
    for ids in enumerate_segmentations(x, vocabulary):
        score = math.fsum(log_prob[phrase_id] for phrase_id in ids)
        if score > best_log:
            best_log = score
            best_ids = ids
    if best_ids is None:
        raise ValueError('frame has no legal segmentation')
    return best_ids, best_log
