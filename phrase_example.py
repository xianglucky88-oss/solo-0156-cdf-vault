"""Runnable workflows for the shared phrase model (phrasevault).

Run all workflows::

    python3 -B phrase_example.py

or a single workflow::

    python3 -B phrase_example.py fit_shared_model

Each workflow states the invariant it checks with assertions and returns a
JSON-serializable observation.  The implementation is stdlib-only and lives
in the ``phrasevault`` package.
"""
import json
import sys

from phrasevault import (best_segmentation, best_segmentation_by_enumeration,
                          decode_phrase_archive, decode_phrase_frame,
                          dumps_json_archive, fit_phrases, inspect_phrase_archive,
                          loads_json_archive, open_phrase_archive, shared_model,
                          update_phrase_model, write_phrase_archive)

# Vocabulary given to every endpoint: all four single symbols plus the
# recurring phrases observed in the raw strings.  Singletons guarantee a
# legal cut for every symbol string.
PHRASES = [(0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 1, 2), (1, 2)]
INITIAL = (8, 8, 8, 8, 1, 1, 1, 1)  # strictly positive given initial model
PSEUDOCOUNT = 1.0
PRECISION = 4096


def fixture():
    """Three endpoints, each holding only unsplit raw symbol strings."""
    endpoints = [
        [(0, 1, 2) * 12, (0, 1) * 10],
        [(2, 3) * 10, (1, 2) * 12],
        [(0, 1, 2, 3) * 8, (2, 3, 0, 1, 2) * 4],
    ]
    frames = [frame for endpoint in endpoints for frame in endpoint]
    result = fit_phrases(frames, PHRASES, INITIAL,
                         pseudocount=PSEUDOCOUNT, precision=PRECISION)
    return endpoints, frames, result


def posterior_formula():
    """Exact posterior expected counts on a hand-computed tiny case."""
    phrases = [(0,), (0, 0)]
    model = shared_model([(0, 0)], phrases, (0.5, 0.5),
                         pseudocount=1.0, precision=10)
    # Segmentations of (0,0) under theta=(.5,.5):
    #   singles  prob .25 -> 2 singleton occurrences
    #   bigram   prob .5  -> 1 bigram occurrence
    # Z=.75, so E_single = 2*(1/3)=2/3 and E_bigram = 1*(2/3)=2/3.
    assert abs(model.weights[0] - (2 / 3 + 1)) < 1e-12
    assert abs(model.weights[1] - (2 / 3 + 1)) < 1e-12
    assert model.frequencies == (5, 5)
    return {'expected': [round(w - 1, 12) for w in model.weights],
            'frequencies': list(model.frequencies)}


def fit_shared_model():
    endpoints, frames, result = fixture()
    model = result.model
    assert result.converged
    assert len(model.frequencies) == len(PHRASES)
    assert all(type(f) is int and f >= 1 for f in model.frequencies)
    assert sum(model.frequencies) == PRECISION
    assert all(p > 0 for p in model.probabilities)
    # Re-segmentation / re-estimation leaves the shared model unchanged.
    updated = update_phrase_model(model, frames,
                                  pseudocount=PSEUDOCOUNT, precision=PRECISION)
    assert updated.frequencies == model.frequencies
    refit = fit_phrases(frames, PHRASES, model,
                        pseudocount=PSEUDOCOUNT, precision=PRECISION)
    assert refit.model.frequencies == model.frequencies
    # The recurring multi-symbol phrases acquire the largest frequency shares.
    ranked = sorted(zip(PHRASES, model.frequencies), key=lambda item: (-item[1], item[0]))
    top_phrases = [list(phrase) for phrase, _ in ranked[:4]]
    multi_rank = {phrase: model.frequencies[i] for i, phrase in enumerate(PHRASES)
                  if len(phrase) > 1}
    singleton_mass = sum(model.frequencies[i] for i, phrase in enumerate(PHRASES)
                         if len(phrase) == 1)
    multi_mass = sum(multi_rank.values())
    assert multi_mass > singleton_mass
    assert multi_rank[(1, 2)] > model.frequencies[1]
    return {'endpoint_frame_counts': [len(endpoint) for endpoint in endpoints],
            'iterations': result.iterations,
            'frequencies': list(model.frequencies),
            'singleton_mass': singleton_mass,
            'multi_phrase_mass': multi_mass,
            'top_phrases': top_phrases,
            'multi_phrase_frequencies': {str(list(p)): f for p, f in multi_rank.items()}}


def viterbi_optimal():
    """Viterbi cuts equal the brute-force optimum on small ambiguous frames."""
    _, frames, result = fixture()
    model = result.model.precision_view()
    checks = []
    for frame in [(0, 2, 0, 3, 0, 2, 1, 2), (2, 3, 0, 1, 2), (0, 1, 2, 3), (0, 0, 0)]:
        segmentation = best_segmentation(frame, model)
        _, best_score = best_segmentation_by_enumeration(frame, model)
        assert abs(segmentation.log_probability - best_score) < 1e-9
        assert segmentation.reconstruct() == frame
        checks.append({'frame': list(frame), 'phrase_ids': list(segmentation.phrase_ids),
                      'phrases': [list(p) for p in segmentation.phrases],
                      'log_probability': round(segmentation.log_probability, 9)})
    return checks


def archive_roundtrip():
    """Every archived frame restores its raw string, independently."""
    endpoints, frames, result = fixture()
    raw = write_phrase_archive(frames, result.model)
    archive = open_phrase_archive(raw)
    assert len(archive) == len(frames)
    assert decode_phrase_archive(archive) == tuple(tuple(frame) for frame in frames)
    restored = []
    for index, original in enumerate(frames):
        # Random access: decode just this one frame from the container.
        one = decode_phrase_frame(archive.model, archive.frame(index))
        assert one == tuple(original)
        restored.append(len(one))
    summaries = inspect_phrase_archive(archive)
    # The stored cut is exactly the Viterbi cut under the archived precision model.
    from phrasevault.bitpack import id_width, unpack_ids
    width = id_width(archive.model.vocabulary.phrase_count)
    for index, original in enumerate(frames):
        record = archive.frame(index)
        stored = tuple(unpack_ids(record.payload, width, record.phrase_count))
        assert stored == best_segmentation(
            original, archive.model).phrase_ids
    return {'archive_bytes': len(raw), 'frames': len(frames),
            'symbol_counts': [row.symbols for row in summaries],
            'phrase_counts': [row.phrases for row in summaries],
            'restored_lengths': restored}


def precision_sweep():
    """Frequencies honor caller precision; too-small precision is rejected."""
    observations = []
    for precision in (8, 32, 256, 4096):
        result = fit_phrases([(0, 1, 2) * 6, (1, 2) * 6], PHRASES, INITIAL,
                             pseudocount=PSEUDOCOUNT, precision=precision)
        frequencies = result.model.frequencies
        assert all(type(f) is int and f >= 1 for f in frequencies)
        assert sum(frequencies) == precision
        observations.append({'precision': precision, 'frequencies': list(frequencies)})
    try:
        fit_phrases([(0, 1)], PHRASES, INITIAL, pseudocount=1.0, precision=4)
    except ValueError:
        observations.append({'precision': 4, 'rejected': True})
    else:
        raise AssertionError('precision smaller than vocabulary accepted')
    return observations


def resegment_stable():
    """Re-cutting with the shared model and re-estimating returns the model."""
    _, frames, result = fixture()
    model = result.model
    first_cuts = [tuple(best_segmentation(f, model).phrase_ids)
                  for f in frames]
    second_cuts = [tuple(best_segmentation(f, model).phrase_ids)
                   for f in frames]
    assert first_cuts == second_cuts  # deterministic re-segmentation
    re_estimated = update_phrase_model(model, frames)
    assert re_estimated.frequencies == model.frequencies
    refit = fit_phrases(frames, PHRASES, model, pseudocount=PSEUDOCOUNT,
                        precision=PRECISION)
    assert refit.model.frequencies == model.frequencies
    return {'frames': len(frames), 'stable_frequencies': list(model.frequencies),
            're_segmentation_deterministic': True, 'refit_matches': True}


def corrupt_archive():
    """Truncated, byte-flipped and appended archives are rejected."""
    _, frames, result = fixture()
    raw = bytearray(write_phrase_archive(frames, result.model))
    for bad in (bytes(raw[:3]), bytes(raw[:-1]), bytes(raw) + b'!'):
        try:
            open_phrase_archive(bad)
        except ValueError:
            continue
        raise AssertionError('malformed phrase archive accepted')
    flipped = bytearray(raw)
    flipped[len(flipped) // 2] ^= 0x01
    try:
        archive = open_phrase_archive(bytes(flipped))
        decode_phrase_archive(archive)
    except ValueError:
        return {'archive_bytes': len(raw), 'corruption_rejected': True}
    raise AssertionError('corrupted phrase archive decoded')


def degenerate_alphabet():
    """Single-symbol vocabulary and empty frames round-trip losslessly."""
    phrases = [(0,)]
    frames = [(0,) * 91, ()]
    result = fit_phrases(frames, phrases, (1.0,), pseudocount=1.0, precision=1)
    assert result.model.frequencies == (1,)
    raw = write_phrase_archive(frames, result.model)
    archive = open_phrase_archive(raw)
    decoded = decode_phrase_archive(archive)
    assert decoded == ((0,) * 91, ())
    assert decode_phrase_frame(archive.model, archive.frame(1)) == ()
    return {'archive_bytes': len(raw), 'decoded_lengths': [len(frame) for frame in decoded]}


def json_archive_roundtrip():
    """JSON interchange preserves the model and every frame cut."""
    frames = [(0, 1, 2) * 4, (2, 3, 0, 1)]
    result = fit_phrases(frames, PHRASES, INITIAL, pseudocount=1.0, precision=256)
    text = dumps_json_archive(frames, result.model)
    model, frame_ids = loads_json_archive(text)
    assert model.frequencies == result.model.frequencies
    assert len(frame_ids) == len(frames)
    for original, (symbols, ids) in zip(frames, frame_ids):
        assert symbols == tuple(original)
        assert ids == tuple(best_segmentation(
            original, model).phrase_ids)
    return {'json_chars': len(text), 'frames': len(frame_ids)}


WORKFLOWS = {work.__name__: work for work in (
    posterior_formula, fit_shared_model, viterbi_optimal, archive_roundtrip,
    precision_sweep, resegment_stable, corrupt_archive, degenerate_alphabet,
    json_archive_roundtrip)}


if __name__ == '__main__':
    selected = sys.argv[1:] or list(WORKFLOWS)
    output = {}
    for name in selected:
        if name not in WORKFLOWS:
            raise SystemExit(f'unknown workflow: {name}; choose from {sorted(WORKFLOWS)}')
        output[name] = WORKFLOWS[name]()
    print(json.dumps(output, ensure_ascii=False, allow_nan=False, indent=2))
