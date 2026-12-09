import itertools
import math
import random
import sys
import unittest
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE))

from cdfvault import (  # noqa: E402
    Alphabet,
    decode_candidate_archive,
    decode_candidate_frames,
    decode_candidate_frame,
    encode_candidate_frame,
    inspect_candidate_archive,
    learn_candidate_codes,
    open_candidate_archive,
    optimize_candidate_mapping,
    pack_candidate_model,
    unpack_candidate_model,
    write_candidate_archive,
)


RECORDS = (
    (0, (0, 1)),
    (2, (0, 2)),
    (0, (0, 2)),
    (3, (2, 3)),
    (2, (2, 4)),
    (1, (0, 1)),
    (4, (2, 4)),
    (5, (4, 5)),
    (1, (1, 5)),
)
SYMBOLS = tuple(symbol for symbol, _ in RECORDS)
LISTS = tuple(candidates for _, candidates in RECORDS)


def exhaustive_entropy(counts, adjacency):
    """Enumerate every unordered feasible partition for small alphabets."""
    k = len(counts)
    best = None

    def visit(index, blocks, assignment):
        nonlocal best
        if index == k:
            class_counts = []
            for code in range(len(blocks)):
                class_counts.append(sum(
                    counts[s] for s in range(k) if assignment[s] == code
                ))
            total = sum(counts)
            entropy = -sum(
                weight / total * math.log2(weight / total)
                for weight in class_counts if weight
            )
            if entropy == 0.0:
                entropy = 0.0
            key = (entropy, tuple(assignment))
            if best is None or key < best:
                best = key
            return
        for code, block in enumerate(blocks):
            if adjacency[index] & block == 0:
                old_block = blocks[code]
                blocks[code] = old_block | (1 << index)
                assignment[index] = code
                visit(index + 1, blocks, assignment)
                blocks[code] = old_block
                assignment[index] = -1
        blocks.append(1 << index)
        assignment[index] = len(blocks) - 1
        visit(index + 1, blocks, assignment)
        blocks.pop()
        assignment[index] = -1

    visit(0, [], [-1] * k)
    return best[0]


class CandidateCodeTests(unittest.TestCase):
    def test_fixture_optimal_mapping_and_roundtrip(self):
        model = learn_candidate_codes(Alphabet(6), [(SYMBOLS[:5], LISTS[:5]),
                                                     (SYMBOLS[5:], LISTS[5:])])
        self.assertEqual(model.mapping, (0, 1, 1, 0, 0, 2))
        self.assertEqual(model.classes, ((0, 3, 4), (1, 2), (5,)))
        self.assertEqual(model.class_counts, (4, 4, 1))
        self.assertTrue(model.optimal)
        self.assertAlmostEqual(model.entropy_bits, 1.3921472236645345, places=12)

        baseline = tuple(SYMBOLS.count(s) for s in range(6))
        baseline_h = -sum(
            count / len(SYMBOLS) * math.log2(count / len(SYMBOLS))
            for count in baseline
        )
        self.assertLess(model.entropy_bits, baseline_h)

        for candidates in LISTS:
            codes = [model.mapping[s] for s in candidates]
            self.assertEqual(len(codes), len(set(codes)))

        frame = encode_candidate_frame(model, SYMBOLS, LISTS)
        self.assertEqual(decode_candidate_frame(model, frame, LISTS), SYMBOLS)

        archive_bytes = write_candidate_archive(model, SYMBOLS, LISTS, block_size=3)
        archive = open_candidate_archive(archive_bytes)
        summaries = inspect_candidate_archive(archive)
        self.assertEqual(tuple(row.symbols for row in summaries), (3, 3, 3))
        self.assertEqual(decode_candidate_archive(archive, LISTS), SYMBOLS)

        visited = []

        def provider(index, count):
            visited.append(index)
            return LISTS[3 * index:3 * index + count]

        lazy = decode_candidate_frames(archive, 1, 3, provider)
        self.assertEqual(lazy, (SYMBOLS[3:6], SYMBOLS[6:9]))
        self.assertEqual(visited, [1, 2])

    def test_station_partition_invariance_and_model_serialization(self):
        model = learn_candidate_codes(Alphabet(6), [(SYMBOLS, LISTS)])
        expected = pack_candidate_model(model)
        partitions = (
            [(SYMBOLS[:5], LISTS[:5]), (SYMBOLS[5:], LISTS[5:])],
            [(SYMBOLS[i:i + 3], LISTS[i:i + 3]) for i in range(0, 9, 3)],
            [(SYMBOLS[i:i + 1], LISTS[i:i + 1]) for i in range(9)],
            [{"symbols": SYMBOLS[:3], "candidate_lists": LISTS[:3]},
             {"symbols": SYMBOLS[3:6], "candidate_lists": LISTS[3:6]},
             {"symbols": SYMBOLS[6:], "candidate_lists": LISTS[6:]}],
        )
        for stations in partitions:
            with self.subTest(stations=len(stations)):
                repartitioned = learn_candidate_codes(Alphabet(6), stations)
                self.assertEqual(pack_candidate_model(repartitioned), expected)
        self.assertEqual(unpack_candidate_model(expected), model)

    def test_tampered_candidate_stream_rejected(self):
        model = learn_candidate_codes(Alphabet(6), [(SYMBOLS, LISTS)])
        raw = write_candidate_archive(model, SYMBOLS, LISTS, block_size=3)
        archive = open_candidate_archive(raw)
        tampered = list(LISTS)
        tampered[0] = (1, 2)
        with self.assertRaises(ValueError):
            decode_candidate_archive(archive, tampered)
        with self.assertRaises(ValueError):
            decode_candidate_archive(archive, LISTS + (LISTS[0],))

    def test_degenerate_cases(self):
        empty_model = learn_candidate_codes(Alphabet(1), [((), ())])
        empty_raw = write_candidate_archive(empty_model, (), ())
        empty_archive = open_candidate_archive(empty_raw)
        self.assertEqual(decode_candidate_archive(empty_archive, ()), ())
        empty_frame = encode_candidate_frame(empty_model, (), ())
        self.assertEqual(decode_candidate_frame(empty_model, empty_frame, ()), ())
        self.assertEqual(empty_frame.bits, 2)

        singleton_lists = ((0,), (1,), (2,), (0,), (1,))
        symbols = (0, 1, 2, 0, 1)
        model = learn_candidate_codes(Alphabet(3), [(symbols, singleton_lists)])
        self.assertEqual(model.mapping, (0, 0, 0))
        self.assertEqual(model.entropy_bits, 0.0)
        frame = encode_candidate_frame(model, symbols, singleton_lists)
        self.assertEqual(decode_candidate_frame(model, frame, singleton_lists), symbols)

    def test_exact_optimizer_matches_exhaustive_search(self):
        rng = random.Random(156)
        for k in range(1, 8):
            for _ in range(80):
                adjacency = [0] * k
                for i, j in itertools.combinations(range(k), 2):
                    if rng.random() < rng.choice((0.1, 0.35, 0.6, 1.0)):
                        adjacency[i] |= 1 << j
                        adjacency[j] |= 1 << i
                counts = [rng.randint(0, 10) for _ in range(k)]
                if sum(counts) == 0:
                    counts[0] = 1
                mapping, classes, class_counts, entropy, optimal, _ = (
                    optimize_candidate_mapping(counts, adjacency)
                )
                self.assertTrue(optimal)
                self.assertAlmostEqual(
                    entropy, exhaustive_entropy(counts, adjacency), places=10
                )
                self.assertEqual(sum(class_counts), sum(counts))
                for cls in classes:
                    for a, b in itertools.combinations(cls, 2):
                        self.assertEqual(adjacency[a] & (1 << b), 0)
                self.assertEqual(
                    tuple(mapping),
                    tuple(optimize_candidate_mapping(counts, adjacency)[0]),
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
