"""Verification suite for the shared phrase model and segmentation archive.

Runs with either::

    python3 -B test_phrasevault.py
    python3 -m pytest -q test_phrasevault.py

The brute-force oracles enumerate every legal segmentation on tiny frames,
so the posterior counts and Viterbi cuts are checked against the exact
definitions rather than against the implementation itself.
"""
import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import phrasevault as pv
from phrasevault.bitpack import id_width, unpack_ids


def brute_expected_counts(frame, probabilities, vocabulary):
    """Exact posterior expected counts by enumerating all segmentations."""
    k = vocabulary.phrase_count
    weights = []
    edge_counts = [0.0] * k

    def visit(position, ids, weight):
        if position == len(frame):
            weights.append(weight)
            for pid in ids:
                edge_counts[pid] += weight
            return
        for length in vocabulary.lengths:
            end = position + length
            if end > len(frame):
                break
            pid = vocabulary.index.get(tuple(frame[position:end]))
            if pid is not None:
                visit(end, ids + [pid], weight * probabilities[pid])

    visit(0, [], 1.0)
    total = math.fsum(weights)
    return tuple(count / total for count in edge_counts)


def brute_best_score(frame, probabilities, vocabulary):
    log_probs = [math.log(p) for p in probabilities]
    best = float('-inf')

    def visit(position, score):
        nonlocal best
        if position == len(frame):
            best = max(best, score)
            return
        for length in vocabulary.lengths:
            end = position + length
            if end > len(frame):
                break
            pid = vocabulary.index.get(tuple(frame[position:end]))
            if pid is not None:
                visit(end, score + log_probs[pid])

    visit(0, 0.0)
    return best


def make_vocab(rng, max_alphabet=3, max_extra=5):
    size = rng.randint(1, max_alphabet)
    phrases = [(s,) for s in range(size)]
    for _ in range(rng.randint(0, max_extra)):
        length = rng.randint(2, 3)
        phrases.append(tuple(rng.randrange(size) for _ in range(length)))
    phrases = list(dict.fromkeys(phrases))
    return pv.PhraseVocabulary.from_phrases(phrases, size)


class VocabularyTests(unittest.TestCase):
    def test_singleton_coverage_required(self):
        with self.assertRaises(ValueError):
            pv.PhraseVocabulary([(0, 1), (1,)], 2)  # missing (0,)
        with self.assertRaises(ValueError):
            pv.PhraseVocabulary([(0,), (0,)], 1)  # duplicate

    def test_symbol_range_and_shape(self):
        with self.assertRaises(ValueError):
            pv.PhraseVocabulary([(0,), (1,)], 1)
        with self.assertRaises(ValueError):
            pv.PhraseVocabulary([], 1)
        with self.assertRaises(ValueError):
            pv.PhraseVocabulary([(0,),], 0)
        # Lists are accepted as phrase sequences and normalized to tuples.
        vocab = pv.PhraseVocabulary([[0], [1]], 2)
        self.assertEqual(vocab.phrases, ((0,), (1,)))
        with self.assertRaises(ValueError):
            vocab.check_frame([0, 2])
        with self.assertRaises(ValueError):
            vocab.check_frame([-1])
        with self.assertRaises(ValueError):
            vocab.check_frame(['x'])


class PrecisionTests(unittest.TestCase):
    def test_quantize_shape(self):
        q = pv.quantize_frequencies([2.0, 3.0, 5.0], 100)
        self.assertEqual(len(q), 3)
        self.assertEqual(sum(q), 100)
        self.assertTrue(all(f >= 1 for f in q))

    def test_quantize_tiny_precision(self):
        q = pv.quantize_frequencies([1.0, 1.0, 1.0], 3)
        self.assertEqual(q, (1, 1, 1))

    def test_precision_must_cover_vocabulary(self):
        with self.assertRaises(ValueError):
            pv.quantize_frequencies([1.0, 1.0], 1)
        with self.assertRaises(ValueError):
            pv.PhraseModel(pv.PhraseVocabulary([(0,), (1,)], 2), (1, 1), 1, 1.0)

    def test_bad_weights(self):
        with self.assertRaises(ValueError):
            pv.quantize_frequencies([0.0, 1.0], 10)
        with self.assertRaises(ValueError):
            pv.quantize_frequencies([float('nan'), 1.0], 10)


class PosteriorTests(unittest.TestCase):
    def test_hand_computed_case(self):
        vocab = pv.PhraseVocabulary([(0,), (0, 0)], 1)
        expected = pv.expected_counts([(0, 0)], (0.5, 0.5), vocab)
        self.assertAlmostEqual(expected[0], 2 / 3, places=12)
        self.assertAlmostEqual(expected[1], 2 / 3, places=12)
        # One-shot model with alpha=1 and precision 10 -> symmetric 5/5.
        model = pv.shared_model([(0, 0)], [(0,), (0, 0)], (0.5, 0.5),
                                pseudocount=1.0, precision=10)
        self.assertEqual(model.frequencies, (5, 5))
        self.assertTrue(all(p > 0 for p in model.probabilities))

    def test_matches_brute_force_random(self):
        rng = random.Random(20261209)
        for _ in range(120):
            vocab = make_vocab(rng)
            k = vocab.phrase_count
            probs = pv.normalize_weights([rng.random() + 0.05 for _ in range(k)])
            frame = tuple(rng.randrange(vocab.alphabet_size)
                          for _ in range(rng.randint(0, 9)))
            got = pv.expected_counts([frame], probs, vocab)
            want = brute_expected_counts(frame, probs, vocab)
            for g, w in zip(got, want):
                self.assertAlmostEqual(g, w, delta=1e-8, msg=(frame, vocab.phrases))

    def test_multi_frame_sums(self):
        vocab = pv.PhraseVocabulary([(0,), (1,), (0, 1)], 2)
        frames = [(0, 1), (0, 0, 1), ()]
        probs = (0.4, 0.4, 0.2)
        got = pv.expected_counts(frames, probs, vocab)
        want = [0.0, 0.0, 0.0]
        for frame in frames:
            part = brute_expected_counts(frame, probs, vocab)
            want = [a + b for a, b in zip(want, part)]
        for g, w in zip(got, want):
            self.assertAlmostEqual(g, w, delta=1e-8)


class ViterbiTests(unittest.TestCase):
    def test_matches_enumeration_random(self):
        rng = random.Random(424242)
        for _ in range(150):
            vocab = make_vocab(rng)
            k = vocab.phrase_count
            weights = [rng.random() + 0.05 for _ in range(k)]
            precision = k + rng.randint(0, 40)
            model = pv.build_model(vocab, weights, precision, 1.0)
            frame = tuple(rng.randrange(vocab.alphabet_size)
                          for _ in range(rng.randint(1, 10)))
            seg = pv.best_segmentation(frame, model)
            self.assertEqual(seg.reconstruct(), frame)
            self.assertEqual(seg.frame, frame)
            best = brute_best_score(frame, model.probabilities, vocab)
            self.assertAlmostEqual(seg.log_probability, best, delta=1e-9)
            # The stored ids must name phrases that exactly cover the frame.
            covered = ()
            for pid in seg.phrase_ids:
                covered += vocab.phrases[pid]
            self.assertEqual(covered, frame)

    def test_empty_frame(self):
        vocab = pv.PhraseVocabulary([(0,)], 1)
        model = pv.build_model(vocab, [1.0], 1, 1.0)
        seg = pv.best_segmentation((), model)
        self.assertEqual(seg.phrase_ids, ())
        self.assertEqual(seg.reconstruct(), ())
        self.assertEqual(seg.probability, 1.0)

    def test_deterministic_tie_break(self):
        # Uniform model over singles + the only bigram: every cut has equal
        # probability for frame (0,0) when theta singles and bigram align.
        vocab = pv.PhraseVocabulary([(0,), (0, 0)], 1)
        model = pv.PhraseModel(vocab, (1, 1), 2, 1.0)
        first = pv.best_segmentation((0, 0), model).phrase_ids
        second = pv.best_segmentation((0, 0), model).phrase_ids
        self.assertEqual(first, second)


class TrainingTests(unittest.TestCase):
    def test_initial_model_must_be_positive(self):
        phrases = [(0,), (1,), (0, 1)]
        frames = [(0, 1)]
        with self.assertRaises(ValueError):
            pv.fit_phrases(frames, phrases, (1.0, 1.0, 0.0), pseudocount=1.0, precision=10)
        with self.assertRaises(ValueError):
            pv.fit_phrases(frames, phrases, (1.0, -1.0, 1.0), pseudocount=1.0, precision=10)
        with self.assertRaises(ValueError):
            pv.fit_phrases(frames, phrases, (1.0, 1.0), pseudocount=1.0, precision=10)
        with self.assertRaises(ValueError):
            pv.fit_phrases(frames, phrases, (1.0, 1.0, 1.0), pseudocount=0.0, precision=10)
        with self.assertRaises(ValueError):
            pv.fit_phrases(frames, phrases, (1.0, 1.0, 1.0), pseudocount=1.0, precision=2)

    def test_fit_idempotent_random(self):
        rng = random.Random(99)
        for trial in range(60):
            vocab = make_vocab(rng, max_alphabet=3, max_extra=5)
            k = vocab.phrase_count
            precision = k + rng.randint(0, 64)
            alpha = rng.choice([0.25, 0.5, 1.0, 2.0])
            frames = [tuple(rng.randrange(vocab.alphabet_size)
                            for _ in range(rng.randint(0, 10)))
                      for _ in range(rng.randint(1, 4))]
            initial = [rng.random() + 0.05 for _ in range(k)]
            result = pv.fit_phrases(frames, vocab, initial, pseudocount=alpha,
                                    precision=precision, tolerance=1e-10)
            model = result.model
            self.assertEqual(sum(model.frequencies), precision)
            self.assertTrue(all(f >= 1 for f in model.frequencies))
            self.assertTrue(all(p > 0 for p in model.probabilities))
            # One more update from the fitted full-precision model is stable.
            updated = pv.update_phrase_model(model, frames, pseudocount=alpha,
                                              precision=precision)
            self.assertEqual(updated.frequencies, model.frequencies,
                             msg=f'trial {trial} update not idempotent')
            # Re-fitting with the fitted model as the given initial yields the
            # same shared model (the "re-segmentation gives the same model").
            again = pv.fit_phrases(frames, vocab, model, pseudocount=alpha,
                                   precision=precision, tolerance=1e-10)
            self.assertEqual(again.model.frequencies, model.frequencies,
                             msg=f'trial {trial} refit differs')
            # The first model is the literal one-step result from the initial.
            direct = pv.shared_model(frames, vocab, initial, pseudocount=alpha,
                                     precision=precision)
            self.assertEqual(result.first_model.frequencies, direct.frequencies)

    def test_exact_tie_singleton_vocab_is_stable(self):
        # Singleton-only vocabulary with exactly tied symbol counts
        # (counts (4, 5, 5), alpha=2 -> weights (6, 7, 7), P=84).  The
        # largest-remainder seat between the tied phrases must be resolved
        # deterministically by phrase index and stay idempotent.
        vocab = pv.PhraseVocabulary([(0,), (1,), (2,)], 3)
        frames = [(2, 2), (1, 2, 2, 1, 1, 1, 1, 0, 2, 0, 0, 0)]
        result = pv.fit_phrases(frames, vocab, (1.0, 1.0, 1.0),
                                pseudocount=2.0, precision=84)
        model = result.model
        self.assertEqual(model.frequencies, (25, 30, 29))
        updated = pv.update_phrase_model(model, frames, pseudocount=2.0, precision=84)
        self.assertEqual(updated.frequencies, model.frequencies)
        refit = pv.fit_phrases(frames, vocab, model, pseudocount=2.0, precision=84)
        self.assertEqual(refit.model.frequencies, model.frequencies)
        raw = pv.write_phrase_archive(frames, model)
        archive = pv.open_phrase_archive(raw)
        self.assertEqual(pv.decode_phrase_archive(archive), tuple(tuple(f) for f in frames))

    def test_recurring_phrase_is_preferred(self):
        phrases = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 1, 2)]
        vocab = pv.PhraseVocabulary.from_phrases(phrases, 3)
        core = (0, 1, 2)
        frames = [core * 30, (0, 1) * 20, (1, 2) * 20]
        initial = tuple([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        result = pv.fit_phrases(frames, vocab, initial, pseudocount=1.0, precision=4096)
        model = result.model
        cuts = pv.segment_all(frames, model.precision_view())
        # The corpus offers exactly 70 multi-symbol units: 30 repetitions of
        # (0,1,2) (each one trigram or one of its bigram covers) plus 20
        # (0,1) and 20 (1,2).  Full recovery means every unit is phrase-cut.
        phrase_cuts = sum(seg.phrase_ids.count(3) + seg.phrase_ids.count(4)
                          + seg.phrase_ids.count(5) for seg in cuts)
        self.assertEqual(phrase_cuts, 70)
        # Every frame still reconstructs exactly from its cut.
        for frame, seg in zip(frames, cuts):
            self.assertEqual(seg.reconstruct(), frame)


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.phrases = [(0,), (1,), (2,), (3,), (0, 1), (2, 3), (0, 1, 2), (1, 2)]
        self.vocab = pv.PhraseVocabulary(self.phrases, 4)
        self.frames = [
            (0, 2, 0, 3, 0, 2, 1, 2) * 7,
            (0, 1, 0, 1, 2, 3) * 5,
            (2, 3, 0, 1, 2),
            (0,),
            (),
        ]
        self.model = pv.fit_phrases(
            self.frames, self.phrases, (10, 10, 10, 10, 1, 1, 1, 1),
            pseudocount=1.0, precision=4096).model

    def test_archive_roundtrip_and_single_frame_decode(self):
        raw = pv.write_phrase_archive(self.frames, self.model)
        archive = pv.open_phrase_archive(raw)
        self.assertEqual(len(archive), len(self.frames))
        decoded_all = pv.decode_phrase_archive(archive)
        self.assertEqual(decoded_all, tuple(tuple(f) for f in self.frames))
        # Any one frame can be decoded on its own.
        for index, original in enumerate(self.frames):
            frame_record = archive.frame(index)
            restored = pv.decode_phrase_frame(archive.model, frame_record)
            self.assertEqual(restored, tuple(original))
            summary = pv.inspect_phrase_archive(archive)[index]
            self.assertEqual(summary.symbols, len(original))

    def test_stored_cut_is_viterbi_under_archive_model(self):
        raw = pv.write_phrase_archive(self.frames, self.model)
        archive = pv.open_phrase_archive(raw)
        for index, original in enumerate(self.frames):
            record = archive.frame(index)
            width = id_width(archive.model.vocabulary.phrase_count)
            stored = unpack_ids(record.payload, width, record.phrase_count)
            optimal = pv.best_segmentation(original, archive.model).phrase_ids
            self.assertEqual(tuple(stored), optimal, msg=f'frame {index} cut mismatch')

    def test_model_wire_roundtrip(self):
        blob = pv.pack_phrase_model(self.model)
        restored = pv.unpack_phrase_model(blob)
        self.assertEqual(restored.vocabulary.phrases, self.model.vocabulary.phrases)
        self.assertEqual(restored.frequencies, self.model.frequencies)
        self.assertEqual(pv.phrase_model_digest(restored), pv.phrase_model_digest(self.model))
        with self.assertRaises(ValueError):
            pv.unpack_phrase_model(blob[:-1])
        with self.assertRaises(ValueError):
            pv.unpack_phrase_model(b'NOPE' + blob[4:])

    def test_frame_wire_crc(self):
        raw = pv.write_phrase_archive(self.frames[:1], self.model)
        archive = pv.open_phrase_archive(raw)
        record = archive.frame(0)
        packed = pv.pack_phrase_frame(record)
        with self.assertRaises(ValueError):
            pv.unpack_phrase_frame(packed[:-1])
        corrupted = bytearray(packed)
        corrupted[20] ^= 0xFF
        with self.assertRaises(ValueError):
            pv.unpack_phrase_frame(bytes(corrupted))

    def test_archive_rejects_corruption(self):
        raw = bytearray(pv.write_phrase_archive(self.frames, self.model))
        for bad in (bytes(raw[:3]), bytes(raw[:-1]), bytes(raw) + b'!'):
            with self.assertRaises(ValueError):
                pv.open_phrase_archive(bad)
        flipped = bytearray(raw)
        # Flip a byte inside the first frame payload region (after header/model/dir).
        flipped[len(raw) // 2] ^= 0x01
        with self.assertRaises(ValueError):
            archive = pv.open_phrase_archive(bytes(flipped))
            pv.decode_phrase_archive(archive)

    def test_wrong_model_rejected(self):
        other = pv.fit_phrases(
            [(0, 1, 2, 3)], self.phrases, (1, 1, 1, 1, 1, 1, 1, 1),
            pseudocount=1.0, precision=64).model
        raw = pv.write_phrase_archive(self.frames[:2], self.model)
        archive = pv.open_phrase_archive(raw)
        with self.assertRaises(ValueError):
            pv.decode_phrase_frame(other, archive.frame(0))

    def test_json_roundtrip(self):
        text = pv.dumps_json_archive(self.frames, self.model)
        model, frame_ids = pv.loads_json_archive(text)
        self.assertEqual(model.frequencies, self.model.frequencies)
        restored_symbols = []
        for original, (symbols, ids) in zip(self.frames, frame_ids):
            self.assertEqual(symbols, tuple(original))
            restored_symbols.append(symbols)
        self.assertEqual(tuple(restored_symbols), tuple(tuple(f) for f in self.frames))
        with self.assertRaises(ValueError):
            pv.model_from_dict({'format': 'wrong', 'kind': 'phrase-model'})


class MultiEndpointScenarioTests(unittest.TestCase):
    def test_shared_model_across_endpoints(self):
        phrases = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 1, 2)]
        endpoints = [
            [(0, 1, 2) * 12, (0, 1) * 8],
            [(1, 2) * 10, (0, 1, 2) * 6],
            [(0, 1) * 5, (2,) * 3],
        ]
        all_frames = [frame for endpoint in endpoints for frame in endpoint]
        result = pv.fit_phrases(all_frames, phrases, [1.0] * len(phrases),
                                pseudocount=0.75, precision=1024)
        raw = pv.write_phrase_archive(all_frames, result.model)
        archive = pv.open_phrase_archive(raw)
        # Frames from each endpoint are independently restorable.
        offset = 0
        for endpoint in endpoints:
            for _ in endpoint:
                original = all_frames[offset]
                restored = pv.decode_phrase_frame(archive.model, archive.frame(offset))
                self.assertEqual(restored, tuple(original))
                offset += 1


if __name__ == '__main__':
    unittest.main(verbosity=2)
