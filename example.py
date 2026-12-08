"""Bounded model-packaging workflows for the conditional range codec."""
import json
import sys

from cdfvault import (Alphabet, bit_budget, decode_archive, decode_frame, decode_frames,
                      encode_frame, inspect_archive, open_archive, pack_frame, pack_model,
                      precision_trials, train, unpack_frame, unpack_model, write_archive)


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


WORKFLOWS = {work.__name__: work for work in (learned_tables, model_roundtrip, bit_roundtrip, sparse_alphabet,
    wrong_context, block_roundtrip, lazy_range, truncated_archive, bill_bits, precision_sweep)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
