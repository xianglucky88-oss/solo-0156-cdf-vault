"""Bounded model-packaging workflows for the conditional range codec."""
import json
import random
import sys

from cdfvault import (Alphabet, bit_budget, decode_archive, decode_frame, decode_frames,
                      encode_frame, inspect_archive, open_archive, pack_frame, pack_model,
                      precision_trials, train, unpack_frame, unpack_model, write_archive)
from cdfvault import (decode_soft_archive, decode_soft_frame, encode_soft_frame,
                      open_soft_archive, pack_soft_frame, pack_soft_model, soft_bit_budget,
                      train_soft, unpack_soft_frame, unpack_soft_model, write_soft_archive)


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


_TRUE = ((0.70, 0.15, 0.10, 0.05), (0.05, 0.10, 0.70, 0.15), (0.20, 0.55, 0.15, 0.10))


def _soft_fixture(samples=900, seed=20261210):
    rng = random.Random(seed)
    records = []
    for _ in range(samples):
        category = rng.randrange(3)
        weights = [0.04, 0.04, 0.04]
        weights[category] = 0.92
        roll, cumulative, symbol = rng.random(), 0.0, 3
        for candidate, probability in enumerate(_TRUE[category]):
            cumulative += probability
            if roll < cumulative:
                symbol = candidate
                break
        records.append((symbol, tuple(weights)))
    # Raw records stay on the endpoints; the central trainer pools them.
    return [records[:300], records[300:600], records[600:]]


def soft_central_fit():
    model = train_soft(Alphabet(4), _soft_fixture(), pseudo=1.0, precision=4096)
    modes = [max(range(4), key=lambda s: model.tables[c].frequencies[s]) for c in range(3)]
    assert modes == [0, 2, 1] and all(min(t.frequencies) >= 1 for t in model.tables)
    assert unpack_soft_model(pack_soft_model(model)).tables == model.tables
    return {'iterations': len(model.history), 'modes': modes,
            'objective_nats': round(model.objective_nats(), 6)}


def _soft_stream(model, length=400):
    rng = random.Random(7)
    symbols, weights = [], []
    for _ in range(length):
        category = rng.randrange(3)
        vector = [0.05, 0.05, 0.05]
        vector[category] = 0.90
        roll, cumulative, symbol = rng.random(), 0.0, 3
        for candidate, probability in enumerate(_TRUE[category]):
            cumulative += probability
            if roll < cumulative:
                symbol = candidate
                break
        symbols.append(symbol)
        weights.append(tuple(vector))
    return symbols, weights


def soft_frame_roundtrip():
    model = train_soft(Alphabet(4), _soft_fixture(600), precision=2048)
    symbols, weights = _soft_stream(model)
    frame = encode_soft_frame(model, symbols, weights)
    wire = pack_soft_frame(frame)
    decoded = decode_soft_frame(model, unpack_soft_frame(wire, model.categories))
    assert decoded == tuple(symbols)
    return {'symbols': frame.symbols, 'payload_bits': frame.bits,
            'weight_bytes': len(frame.weight_bytes), 'wire_bytes': len(wire)}


def soft_wrong_series():
    model = train_soft(Alphabet(4), _soft_fixture(300), precision=1024)
    symbols, weights = _soft_stream(model, 120)
    wire = bytearray(pack_soft_frame(encode_soft_frame(model, symbols, weights)))
    wire[-8] ^= 0xFF  # corrupt a byte inside the carried probability series
    try:
        unpack_soft_frame(bytes(wire), model.categories)
    except ValueError:
        return 'tampered probability series rejected'
    raise AssertionError('corrupt series accepted')


def soft_archive_roundtrip():
    model = train_soft(Alphabet(4), _soft_fixture(), precision=4096)
    symbols, weights = _soft_stream(model, 1000)
    blob = write_soft_archive(model, symbols, weights, block_size=128)
    archive = open_soft_archive(blob)
    assert decode_soft_archive(archive) == tuple(symbols)
    return {'archive_bytes': len(blob), 'frames': len(archive.spans)}


def soft_bill_bits():
    model = train_soft(Alphabet(4), _soft_fixture(), precision=4096)
    symbols, weights = _soft_stream(model, 1000)
    report = soft_bit_budget(model, symbols, weights)
    assert abs(report.payload_bits - report.expected_bits) < 5
    return {'expected_bits': round(report.expected_bits, 2),
            'payload_bits': report.payload_bits, 'weight_bits': report.weight_bits,
            'wire_bits': report.wire_bits, 'fixed_width_bits': report.fixed_width_bits}


WORKFLOWS = {work.__name__: work for work in (learned_tables, model_roundtrip, bit_roundtrip, sparse_alphabet,
    wrong_context, block_roundtrip, lazy_range, truncated_archive, bill_bits, precision_sweep,
    soft_central_fit, soft_frame_roundtrip, soft_wrong_series, soft_archive_roundtrip, soft_bill_bits)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
