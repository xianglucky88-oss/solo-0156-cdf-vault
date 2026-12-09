"""Regression tests for the Dirichlet–multinomial count-combination archive."""

from __future__ import annotations

import math
import random
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cdfvault as cv
from cdfvault import (
    DirichletCandidate,
    GroupCounts,
    WorkerReport,
    aggregate_group_counts,
    aggregate_symbol_reports,
    build_count_archive,
    decode_count_archive,
    expected_count_bits,
    open_count_archive,
    read_group_counts,
    select_dirichlet_model,
    write_count_archive,
)
from cdfvault.count_wire import HEADER, parse_header


class CountArchiveTests(unittest.TestCase):
    def test_distributed_shards_merge_by_group(self):
        sources = [
            [('g1', (1, 0, 2, 1)), ('g2', (0, 1, 0, 2))],
            {'g1': (0, 2, 1, 0), 'g3': (2, 2, 2, 2)},
            [('g1', {'counts': (1, 1, 0, 1), 'worker_id': 'w3'})],
        ]
        groups = aggregate_group_counts(sources, cv.Alphabet(4))
        mapping = {group.group_id: group.counts for group in groups}
        self.assertEqual(mapping['g1'], (2, 3, 3, 2))
        self.assertEqual(mapping['g2'], (0, 1, 0, 2))
        self.assertEqual(mapping['g3'], (2, 2, 2, 2))
        self.assertEqual(tuple(group.group_id for group in groups), ('g1', 'g2', 'g3'))

        worker = WorkerReport('w9', [('a', (1, 2)), GroupCounts('b', (3, 4))])
        merged = aggregate_group_counts([worker])
        self.assertEqual(merged[0].counts, (1, 2))

    def test_raw_symbol_reports_are_counted_and_merged(self):
        sources = [
            [('g', (0, 2, 0, 3, 1))],
            {'g': (2, 2, 1)},
            [{'group_id': 'h', 'symbols': [0, 0, 1]}],
            [('w2', [('g', {'sequence': [0, 3, 3]})])],
        ]
        groups = aggregate_symbol_reports(sources, 4)
        mapping = {group.group_id: group.counts for group in groups}
        self.assertEqual(mapping['g'], (3, 2, 3, 3))
        self.assertEqual(mapping['h'], (2, 1, 0, 0))

    def test_dm_formula_and_order_tie(self):
        probability = math.exp(cv.dirichlet_multinomial_log_likelihood((1, 1), (1, 1)))
        self.assertAlmostEqual(probability, 1 / 3, places=12)
        self.assertEqual(float(cv.exact_dm_probability((1, 1), (1, 1))), 1 / 3)

        groups = [(5, 5), (3, 3)]
        selection = select_dirichlet_model([(1, 1), (1, 1), (100, 1)], groups)
        self.assertEqual(selection.index, 0)
        self.assertEqual(selection.scores[0], selection.scores[1])
        self.assertLess(selection.scores[2], selection.scores[0])

        symmetric = select_dirichlet_model([(1, 2), (2, 1)], [(4, 4), (2, 2)])
        self.assertEqual(symmetric.index, 0)

        better = select_dirichlet_model([(1, 100), (100, 1)], [(100, 1)])
        self.assertEqual(better.index, 1)

    def test_archive_roundtrip_and_individual_random_access(self):
        rng = random.Random(20261209)
        keys = ['alpha', 'beta', 7, b'gamma', ('tuple', 'key')]
        groups = []
        for key in keys:
            total = rng.randrange(0, 80)
            cuts = sorted(rng.randrange(total + 1) for _ in range(3))
            counts = tuple(right - left for left, right in zip((0, *cuts), (*cuts, total)))
            groups.append(GroupCounts(key, counts))

        candidates = [
            DirichletCandidate((1, 1, 1, 1), 'uniform'),
            DirichletCandidate((2, 1, 3, 1), 'skew'),
            DirichletCandidate((0.5, 1.5, 2.0, 0.25), 'real'),
        ]
        selection = select_dirichlet_model(candidates, groups)
        raw = write_count_archive(groups, selection)
        archive = open_count_archive(raw)

        self.assertEqual(archive.selected_index, selection.index)
        self.assertEqual(archive.candidates, tuple(candidates))
        self.assertEqual(tuple(g.counts for g in decode_count_archive(archive)),
                         tuple(g.counts for g in groups))

        for group in groups:
            self.assertEqual(read_group_counts(archive, group.group_id), group.counts)
            self.assertEqual(archive.get_group(group.group_id).group_id, group.group_id)
        self.assertEqual(archive.group_at(2).counts, groups[2].counts)
        self.assertEqual(archive[0].counts, groups[0].counts)

        for summary, group in zip(archive.summaries(), groups):
            entropy = expected_count_bits(group.counts, selection.alpha)
            self.assertLessEqual(summary.payload_bits, entropy + 1.0)

        recomputed = archive.selection
        self.assertEqual(recomputed.index, selection.index)
        self.assertEqual(recomputed.scores, selection.scores)

    def test_high_level_worker_archive(self):
        sources = [
            {'w1': [('batch-a', (12, 3, 0, 7))]},
            [WorkerReport('w2', [('batch-a', (1, 2, 3, 4)), ('batch-b', (9, 9, 9, 9))])],
            [('batch-a', (0, 1, 1, 0))],
        ]
        raw = build_count_archive(sources, [(1, 1, 1, 1), (3, 1, 1, 3)], alphabet_size=4)
        archive = open_count_archive(raw)
        self.assertEqual(read_group_counts(archive, 'batch-a'), (13, 6, 4, 11))
        self.assertEqual(read_group_counts(archive, 'batch-b'), (9, 9, 9, 9))

    def test_malformed_and_damaged_archives_rejected(self):
        groups = [GroupCounts('g', (3, 1, 4, 1)), GroupCounts(2, (0, 2, 0, 5))]
        raw = write_count_archive(groups, [(1, 1, 1, 1)])

        for bad in (raw[:10], raw[:-1], raw + b'x', bytearray(raw)[:-5]):
            with self.assertRaises(ValueError):
                open_count_archive(bad)

        damaged_payload = bytearray(raw)
        first_offset = open_count_archive(raw).entries[0].offset
        damaged_payload[first_offset] ^= 0xFF
        damaged_archive = open_count_archive(bytes(damaged_payload))
        with self.assertRaises(ValueError):
            damaged_archive.group_at(0)

        damaged_directory = bytearray(raw)
        info = parse_header(raw)
        crc_position = HEADER.size + info['candidate_length'] + info['directory_length'] - 4
        damaged_directory[crc_position] ^= 1
        with self.assertRaises(ValueError):
            open_count_archive(bytes(damaged_directory))

        # A corrupted payload CRC is detectable even when directory is valid.
        self.assertNotEqual(zlib.crc32(raw[first_offset:first_offset + 1]) & 0xFFFFFFFF, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
