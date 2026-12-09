"""Bounded model-packaging workflows for the conditional range codec."""
import json
import math
import sys

from cdfvault import (Alphabet, bit_budget, decode_archive, decode_frame, decode_frames,
                      decode_quantized_archive, decode_quantized_frames, encode_frame,
                      inspect_archive, inspect_quantized_archive, learn_quantizer, open_archive,
                      open_quantized_archive, pack_frame, pack_model, pack_quantized_model,
                      precision_trials, quantization_cost, train, train_quantizer, unpack_frame,
                      unpack_model, unpack_quantized_model, write_archive, write_quantized_archive)


def fixture(repetitions=40):
    symbols = (0, 2, 0, 3, 0, 2, 1, 2) * repetitions
    contexts = (0, 1) * (len(symbols) // 2)
    model = train(Alphabet(4), 2, [(symbols, contexts)])
    return model, symbols, contexts


def _normal(seed):
    """Deterministic standard normal, so the workflows need no third-party library."""
    first = ((seed * 75 + 1293) % 8191 + 1) / 8192
    second = ((seed * 421 + 2021) % 8191 + 1) / 8192
    return math.sqrt(-2.0 * math.log(first)) * math.cos(2 * math.pi * second)


def feature_fixture(stations=3, per_station=120):
    """Real-valued station samples whose distribution shifts by station."""
    sources = (((-4.0, 0.6), (-2.0, 0.8)), ((0.5, 0.7), (2.0, 1.0)), ((4.5, 0.5), (3.0, 0.9)))
    samples = []
    for index, (mean, spread) in enumerate(source for station in sources for source in station):
        features, contexts = [], []
        for offset in range(per_station):
            features.append(mean + spread * _normal(1000 * index + offset))
            contexts.append(offset % 2)
        samples.append((features, contexts))
    return samples[:stations]


def quantizer_learning():
    samples = feature_fixture()
    model = train_quantizer(6, 2, samples, weight=2500.0)
    assert model.quantizer.codewords == 6
    assert all(table.total == 4096 and min(table.frequencies) >= 1 for table in model.model.tables)
    cost = quantization_cost(model.quantizer, 2, samples, weight=2500.0)
    return [list(model.quantizer.thresholds), list(model.quantizer.reconstruction), cost]


def quantizer_partition_invariance():
    samples = feature_fixture()
    merged = [([feature for features, _ in samples for feature in features],
               [context for _, contexts in samples for context in contexts])]
    reversed_streams = [(features[::-1], contexts[::-1]) for features, contexts in samples]
    first = train_quantizer(5, 2, samples, weight=3000.0)
    second = train_quantizer(5, 2, merged, weight=3000.0)
    third = train_quantizer(5, 2, reversed_streams, weight=3000.0)
    assert first.quantizer == second.quantizer == third.quantizer
    assert first.model == second.model == third.model
    return [len(first.quantizer.thresholds), list(first.quantizer.reconstruction)]


def quantized_archive_roundtrip():
    samples = feature_fixture(stations=2, per_station=90)
    features = [feature for station, _ in samples for feature in station]
    contexts = [context for _, station in samples for context in station]
    model = train_quantizer(5, 2, samples, weight=1500.0)
    raw = write_quantized_archive(model, features, contexts, block_size=37)
    archive = open_quantized_archive(raw)
    assert archive.quantized_model == model
    recovered = decode_quantized_archive(archive, contexts)
    assert recovered == model.decode(model.encode(features))
    selected = decode_quantized_frames(archive, 1, 3,
                                       lambda index, count: contexts[37 * index:37 * index + count])
    assert selected == (recovered[37:74], recovered[74:111])
    summaries = inspect_quantized_archive(archive)
    assert summaries[0].symbols == 37 and len(summaries) == 5
    return [len(raw), [row.symbols for row in summaries], list(recovered[:2])]


def quantized_model_wire():
    model = train_quantizer(4, 2, feature_fixture(stations=1, per_station=40), weight=100.0)
    encoded = pack_quantized_model(model)
    assert unpack_quantized_model(encoded) == model
    for bad in (encoded[:-1], encoded[:3]):
        try:
            unpack_quantized_model(bad)
        except ValueError:
            continue
        raise AssertionError('malformed quantized model accepted')
    return len(encoded)


def quantizer_budget():
    samples = feature_fixture()
    light = learn_quantizer(3, 2, samples, weight=50.0)
    heavy = learn_quantizer(3, 2, samples, weight=8000.0)
    assert light.codewords == heavy.codewords == 3
    for weight, chosen, rival in ((50.0, light, heavy), (8000.0, heavy, light)):
        assert quantization_cost(chosen, 2, samples, weight=weight) <= quantization_cost(rival, 2, samples, weight=weight)
    return [light.reconstruction, heavy.reconstruction]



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
    wrong_context, block_roundtrip, lazy_range, truncated_archive, bill_bits, precision_sweep,
    quantizer_learning, quantizer_partition_invariance, quantized_model_wire, quantized_archive_roundtrip,
    quantizer_budget)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
