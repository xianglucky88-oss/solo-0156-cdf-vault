"""Bounded model-packaging workflows for the conditional range codec."""
import json
import math
import sys

from cdfvault import (Alphabet, bit_budget, decode_archive, decode_candidate_archive,
                      decode_candidate_frames, decode_frame, decode_frames,
                      encode_frame, inspect_archive, inspect_candidate_archive,
                      learn_candidate_codes, open_archive, open_candidate_archive,
                      pack_candidate_model, pack_frame, pack_model,
                      precision_trials, train, unpack_frame, unpack_model,
                      write_archive, write_candidate_archive)


def fixture(repetitions=40):
    symbols = (0, 2, 0, 3, 0, 2, 1, 2) * repetitions
    contexts = (0, 1) * (len(symbols) // 2)
    model = train(Alphabet(4), 2, [(symbols, contexts)])
    return model, symbols, contexts


def learned_tables():
    model, *_ = fixture()
    frequencies = tuple(table.frequencies for table in model.tables)
    assert frequencies[0].index(max(frequencies[0])) == 0
    assert frequencies[1].index(max(frequencies[1])) == 2
    assert all(sum(row) == 4096 and min(row) >= 1 for row in frequencies)
    return frequencies


def model_roundtrip():
    model, *_ = fixture()
    encoded = pack_model(model)
    assert unpack_model(encoded) == model
    try:
        unpack_model(encoded[:-1])
    except ValueError:
        return len(encoded)
    raise AssertionError('truncated model accepted')


def bit_roundtrip():
    model, symbols, contexts = fixture(51)
    frame = encode_frame(model, symbols, contexts)
    assert decode_frame(model, unpack_frame(pack_frame(frame)), contexts) == symbols
    assert pack_frame(frame) == pack_frame(encode_frame(model, iter(symbols), iter(contexts)))
    return [frame.symbols, frame.bits]


def sparse_alphabet():
    model = train(Alphabet(1), 2, [], precision=1)
    frame = encode_frame(model, [0] * 91, [1] * 91)
    empty = encode_frame(model, [], [])
    assert frame.bits == empty.bits == 2 and decode_frame(model, frame, [1] * 91) == (0,) * 91
    assert decode_frame(model, empty, []) == ()
    return frame.bits


def wrong_context():
    model, symbols, contexts = fixture(1)
    frame = encode_frame(model, symbols, contexts)
    for contender, context in [(model, contexts[::-1]), (fixture(2)[0], contexts[:-1]),
                                (train(Alphabet(4), 2, []), contexts)]:
        try:
            decode_frame(contender, frame, context)
        except ValueError:
            continue
        raise AssertionError('mismatched frame identity accepted')
    return frame.context_id.hex()


def block_roundtrip():
    model, symbols, contexts = fixture(7)
    raw = write_archive(model, symbols, contexts, block_size=13)
    archive = open_archive(raw)
    assert decode_archive(archive, iter(contexts)) == symbols
    frames = inspect_archive(archive)
    assert tuple(row.symbols for row in frames) == (13, 13, 13, 13, 4)
    return [len(raw), [row.symbols for row in frames]]


def lazy_range():
    model, symbols, contexts = fixture(5)
    data = bytearray(write_archive(model, symbols, contexts, block_size=9))
    data[-1] ^= 1
    archive = open_archive(data)
    visited = []

    def provide(index, count):
        visited.append(index)
        return contexts[9 * index:9 * index + count]

    frames = decode_frames(archive, 1, 3, provide)
    assert frames == (symbols[9:18], symbols[18:27]) and visited == [1, 2]
    try:
        archive.frame(4)
    except ValueError:
        return visited
    raise AssertionError('damaged last frame accepted')


def truncated_archive():
    model, symbols, contexts = fixture(1)
    raw = write_archive(model, symbols, contexts, block_size=3)
    for bad in (raw[:3], raw[:-1], raw + b'!'):
        try:
            open_archive(bad)
        except ValueError:
            continue
        raise AssertionError('malformed archive accepted')
    return len(raw)


def bill_bits():
    model, symbols, contexts = fixture(320)
    report = bit_budget(model, symbols, contexts)
    assert abs(report.payload_bits - report.expected_bits) < 3
    assert report.payload_bits < report.wire_bits < report.fixed_width_bits
    return [report.payload_bits, report.wire_bits, report.fixed_width_bits]


def precision_sweep():
    _, symbols, contexts = fixture(9)
    trials = precision_trials(Alphabet(4), 2, [(symbols, contexts)], (symbols, contexts), [4, 64, 256])
    assert trials[0].total_bits <= trials[-1].total_bits
    assert {trial.precision for trial in trials} == {4, 64, 256}
    return [(trial.precision, trial.total_bits) for trial in trials]


def candidate_shared_code():
    records = (
        (0, (0, 1)), (2, (0, 2)), (0, (0, 2)), (3, (2, 3)), (2, (2, 4)),
        (1, (0, 1)), (4, (2, 4)), (5, (4, 5)), (1, (1, 5)),
    )
    symbols = tuple(symbol for symbol, _ in records)
    candidate_lists = tuple(candidates for _, candidates in records)
    stations = [
        (symbols[:5], candidate_lists[:5]),
        (symbols[5:], candidate_lists[5:]),
    ]
    model = learn_candidate_codes(Alphabet(6), stations)
    assert model.mapping == (0, 1, 1, 0, 0, 2)
    assert model.classes == ((0, 3, 4), (1, 2), (5,))
    assert all(len({model.mapping[s] for s in candidates}) == len(candidates)
               for candidates in candidate_lists)

    grouped_three = [(symbols[i:i + 3], candidate_lists[i:i + 3])
                     for i in range(0, len(symbols), 3)]
    grouped_singletons = [(symbols[i:i + 1], candidate_lists[i:i + 1])
                          for i in range(len(symbols))]
    partitions = (
        stations,
        grouped_three,
        [grouped_three[2], grouped_three[0], grouped_three[1]],
        [(symbols, candidate_lists)],
        grouped_singletons,
    )
    canonical_blob = pack_candidate_model(model)
    for partition in partitions[1:]:
        repartitioned = learn_candidate_codes(Alphabet(6), partition)
        assert pack_candidate_model(repartitioned) == canonical_blob

    raw = write_candidate_archive(model, symbols, candidate_lists, block_size=3)
    archive = open_candidate_archive(raw)
    summaries = inspect_candidate_archive(archive)
    assert tuple(row.symbols for row in summaries) == (3, 3, 3)
    assert decode_candidate_archive(archive, candidate_lists) == symbols

    visited = []

    def provide_candidates(index, count):
        visited.append(index)
        return candidate_lists[3 * index:3 * index + count]

    lazy = decode_candidate_frames(archive, 1, 3, provide_candidates)
    assert lazy == (symbols[3:6], symbols[6:9]) and visited == [1, 2]

    tampered = list(candidate_lists)
    tampered[0] = (1, 2)
    try:
        decode_candidate_archive(archive, tampered)
    except ValueError:
        pass
    else:
        raise AssertionError('tampered candidate list was accepted')

    counts = tuple(symbols.count(symbol) for symbol in range(6))
    total = sum(counts)
    baseline_entropy = -sum(count / total * math.log2(count / total)
                            for count in counts if count)
    return {
        'mapping': list(model.mapping),
        'classes': [list(cls) for cls in model.classes],
        'class_counts': list(model.class_counts),
        'entropy_bits': round(model.entropy_bits, 6),
        'baseline_entropy_bits': round(baseline_entropy, 6),
        'frame_symbols': [row.symbols for row in summaries],
        'payload_bits': [row.payload_bits for row in summaries],
        'archive_bytes': len(raw),
        'station_partitions': len(partitions),
        'decoded': list(decode_candidate_archive(archive, candidate_lists)),
    }


WORKFLOWS = {work.__name__: work for work in (learned_tables, model_roundtrip, bit_roundtrip, sparse_alphabet,
    wrong_context, block_roundtrip, lazy_range, truncated_archive, bill_bits, precision_sweep,
    candidate_shared_code)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
