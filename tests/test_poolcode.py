"""poolcode 的性质测试，仅使用标准库，直接 ``python3 tests/test_poolcode.py`` 运行。

覆盖十条需求不变量：
1. 共现图色数与暴力枚举一致；
2. 着色达到暴力最小经验熵，平局选择规范向量；
3. 同清单符号两两可区分，未观测符号也在模型内；
4. 分站方式与合并顺序不改变模型字节；
5. 帧无损往返，空帧与单符号字母表退化正常；
6. 读者仅凭归档与逐位置清单还原，清单错误被拒绝；
7. 归档截断、追加、校验和、目录越界均被拒绝；
8. 规范 Huffman 满足 Kraft 等式且完全确定；
9. 统计与模型线格式可往返并拒绝非法数据；
10. 求解预算耗尽时显式失败而非给出错误模型。
"""
import itertools
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import poolcode as pc
from poolcode.chromatic import chromatic_number
from poolcode.entropy import empirical_entropy
from poolcode.graph import build_graph
from poolcode.stats import pack_stats, unpack_stats
from poolcode.wire import (WireError, pack_model, unpack_archive,
                           unpack_model, unpack_frame, pack_frame)


def edge_lists(vertices, edges):
    lists = {tuple(sorted(edge)) for edge in edges}
    for vertex in vertices:
        lists.add((vertex,))
    return tuple(sorted(lists))


def brute_chromatic(vertex_count, edges):
    for colors in range(1, vertex_count + 1):
        for coloring in itertools.product(range(colors), repeat=vertex_count):
            if all(coloring[a] != coloring[b] for a, b in edges):
                return colors
    return vertex_count


def brute_optimal(symbols, lists, counts):
    position = {symbol: index for index, symbol in enumerate(symbols)}
    best = None
    for coloring in itertools.product(range(len(symbols)), repeat=len(symbols)):
        if any(len({coloring[position[s]] for s in candidate}) != len(candidate)
               for candidate in lists):
            continue
        remap: dict[int, int] = {}
        canonical = []
        for color in coloring:
            if color not in remap:
                remap[color] = len(remap)
            canonical.append(remap[color])
        weights = [0] * len(remap)
        for index, color in enumerate(canonical):
            weights[color] += counts[symbols[index]]
        key = (empirical_entropy(weights), tuple(canonical))
        if best is None or key < best[0]:
            best = (key, tuple(canonical))
    return best


class PoolcodeTests(unittest.TestCase):
    def test_chromatic_matches_brute_force(self):
        rng = random.Random(7)
        for _ in range(40):
            n = rng.randint(1, 8)
            edges = {(a, b) for a in range(n) for b in range(a + 1, n)
                     if rng.random() < 0.35}
            lists = edge_lists(range(n), edges)
            graph = build_graph(tuple(range(n)), lists)
            chi, _ = chromatic_number(graph, 10 ** 6)
            self.assertEqual(chi, brute_chromatic(n, edges))

    def test_minimum_entropy_matches_brute_force(self):
        rng = random.Random(42)
        checked = 0
        while checked < 25:
            n = rng.randint(1, 6)
            raw = {tuple(sorted(rng.sample(range(n), rng.randint(1, min(3, n)))))
                   for _ in range(rng.randint(1, 5))}
            lists = tuple(sorted(raw | {(v,) for v in range(n)}))
            counts = {v: rng.randint(0, 9) for v in range(n)}
            result = pc.train(pc.SiteStats(counts=counts, lists=lists),
                              max_nodes=10 ** 6)
            expected = brute_optimal(tuple(range(n)), lists, counts)
            self.assertAlmostEqual(result.entropy_bits, expected[0][0], places=9)
            self.assertEqual(result.model.class_of, expected[1])
            checked += 1

    def test_lists_are_distinguishable_including_unseen_symbols(self):
        lists = ((0, 1), (1, 2), (5, 0))
        result = pc.train(pc.local_stats([0, 1, 0, 2], lists))
        self.assertIn(5, result.model.symbols)
        position = {s: i for i, s in enumerate(result.model.symbols)}
        for candidate in lists:
            classes = {result.model.class_of[position[s]] for s in candidate}
            self.assertEqual(len(classes), len(candidate))

    def test_station_split_and_merge_order_invariance(self):
        lists = ((0, 1, 4), (1, 2), (2, 3), (3, 0), (4,))
        stream = [0, 1, 2, 3, 0, 4, 2, 1, 0, 3, 4, 1, 2, 0, 3]
        splits = [[stream], [stream[:5], stream[5:10], stream[10:]],
                  [stream[::3], stream[1::3], stream[2::3]]]
        packed = []
        for parts in splits:
            stats = pc.merge_stats(pc.local_stats(part, lists) for part in parts)
            packed.append(pack_model(pc.train(stats).model))
        self.assertEqual(len(set(packed)), 1)
        left = pc.local_stats(stream[:7], lists)
        right = pc.local_stats(stream[7:], lists)
        self.assertEqual(
            pack_model(pc.train(pc.merge_stats([left, right])).model),
            pack_model(pc.train(pc.merge_stats([right, left])).model))

    def test_frame_roundtrip_and_degenerate_inputs(self):
        result = pc.train(pc.local_stats([0, 1, 2, 1, 0, 2], ((0, 1), (2, 1))))
        model = result.model
        position_lists = ((0, 1), (2, 1), (2, 1))
        payload, bits = pc.encode_frame(model, [0, 1, 2], position_lists)
        self.assertEqual(pc.decode_frame(model, payload, bits, position_lists),
                         (0, 1, 2))
        empty_payload, empty_bits = pc.encode_frame(model, [], [])
        self.assertEqual((empty_payload, empty_bits), (b'', 0))
        self.assertEqual(pc.decode_frame(model, b'', 0, []), ())
        single = pc.train(pc.local_stats([7, 7, 7], ((7,),)))
        payload, bits = pc.encode_frame(single.model, [7, 7, 7], ((7,),) * 3)
        self.assertEqual(
            pc.decode_frame(single.model, payload, bits, ((7,),) * 3), (7, 7, 7))

    def test_reader_needs_only_archive_and_position_lists(self):
        lists = ((0, 1), (1, 2), (2, 0))
        result = pc.train(pc.merge_stats([
            pc.local_stats([0, 1, 2, 0, 1], lists),
            pc.local_stats([2, 0, 1, 2, 2, 0], lists)]))
        model = result.model
        first = [lists[i % 3] for i in range(5)]
        second = [lists[(i + 1) % 3] for i in range(4)]
        blob = pc.write_archive(model, [('a', [0, 1, 2, 0, 1], first),
                                        ('b', [2, 0, 1, 2], second)])
        archive = pc.open_archive(blob)
        frame = archive.frame(1)
        self.assertEqual(
            pc.decode_frame(model, frame.payload, frame.valid_bits, second),
            (2, 0, 1, 2))
        self.assertEqual(pc.decode_archive(archive, [first, second]),
                         ((0, 1, 2, 0, 1), (2, 0, 1, 2)))
        with self.assertRaises(ValueError):
            pc.decode_frame(model, frame.payload, frame.valid_bits,
                            [((0, 2),)] + second[1:])

    def test_corrupt_archives_are_rejected(self):
        model = pc.train(pc.local_stats([0, 1], ((0, 1),))).model
        blob = pc.write_archive(model, [('f', [0, 1], ((0,), (1,)))])
        for bad in (blob[:20], blob[:-1], blob + b'x'):
            with self.assertRaises(ValueError):
                pc.open_archive(bad)
        _, entries = unpack_archive(blob)
        bad = bytearray(blob)
        offset_bytes = entries[0].offset.to_bytes(8, 'big')
        index = bytes(bad).find(offset_bytes)
        bad[index:index + 8] = (len(blob) + 1000).to_bytes(8, 'big')
        with self.assertRaises(WireError):
            unpack_archive(bytes(bad))

    def test_canonical_huffman_is_deterministic_and_complete(self):
        weights = [1, 1, 2, 4, 8]
        lists = tuple(sorted({(i, j) for i in range(5) for j in range(i + 1, 5)}))
        first = pc.train(pc.SiteStats(counts=dict(enumerate(weights)), lists=lists))
        second = pc.train(pc.SiteStats(counts=dict(enumerate(weights)), lists=lists))
        self.assertEqual(pack_model(first.model), pack_model(second.model))
        kraft = sum(2 ** -len(code) for code in first.model.codewords)
        self.assertAlmostEqual(kraft, 1.0)
        self.assertEqual(sorted(len(c) for c in first.model.codewords),
                         [1, 2, 3, 4, 4])

    def test_wire_roundtrips_and_validation(self):
        result = pc.train(pc.local_stats([0, 0, 1], ((0, 1), (1, 2))))
        self.assertEqual(unpack_model(pack_model(result.model)), result.model)
        stats = pc.local_stats([0, 0, 1], ((0, 1), (1, 2)))
        self.assertEqual(unpack_stats(pack_stats(stats)), stats)
        segment = pack_frame('f', 2, b'\x0f', 5)
        self.assertEqual(unpack_frame(segment), (2, b'\x0f', 5))
        for malformed in (b'{}', b'not json',
                          b'{"format":"poolcode-stats/1","counts":[],"lists":[[]]}'):
            with self.assertRaises(ValueError):
                unpack_stats(malformed)
        tampered = bytearray(pack_model(result.model))
        tampered[-1] ^= 0xFF
        with self.assertRaises(ValueError):
            unpack_model(bytes(tampered))

    def test_solver_budget_is_enforced(self):
        edges = [(i, (i + 1) % 5) for i in range(5)]
        edges += [(i, i + 5) for i in range(5)]
        edges += [((i + 5), (i + 2) % 5 + 5) for i in range(5)]
        lists = edge_lists(range(10), edges)
        with self.assertRaises(pc.SolverLimit):
            pc.train(pc.SiteStats(counts={i: 1 for i in range(10)},
                                  lists=lists), max_nodes=2)

    def test_invalid_inputs_are_rejected(self):
        model = pc.train(pc.local_stats([0, 1], ((0, 1),))).model
        with self.assertRaises(ValueError):
            pc.encode_frame(model, [9], ((0, 1),))
        with self.assertRaises(ValueError):
            pc.local_stats([0], ((1,),))
        for symbol in (-1, 2 ** 32, 'x', 1.5, True):
            with self.assertRaises(ValueError):
                pc.local_stats([symbol], ((0, 1),))
        with self.assertRaises(ValueError):
            pc.write_archive(model, [('a', [0], ((0,),)), ('a', [1], ((1,),))])


if __name__ == '__main__':
    unittest.main(verbosity=2)
