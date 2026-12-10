"""Bounded model-packaging workflows for the conditional range codec."""
import json
import sys

from cdfvault import (Alphabet, Frame, bit_budget, decode_archive, decode_frame, decode_frames,
                      encode_frame, inspect_archive, open_archive, pack_frame, pack_model,
                      precision_trials, train, unpack_frame, unpack_model, write_archive)


def fixture(repetitions=40, order=1):
    symbols = (0, 2, 0, 3, 0, 2, 1, 2) * repetitions
    model = train(Alphabet(4), order, [symbols])
    return model, symbols


def learned_tables():
    model, symbols = fixture()
    assert len(model.tables) == 5  # empty history plus one per symbol at order 1
    frequencies = tuple(table.frequencies for table in model.tables)
    assert frequencies[1].index(max(frequencies[1])) == 2  # history (0,) is followed by 2
    assert frequencies[3].index(max(frequencies[3])) == 0  # history (2,) is always followed by 0
    assert all(sum(row) == 4096 and min(row) >= 1 for row in frequencies)
    pieces = [symbols[:11], symbols[11:37], symbols[37:]]
    assert train(Alphabet(4), 1, pieces) == model  # split data keeps the history
    assert train(Alphabet(4), 1, [(symbol,) for symbol in symbols]) == model
    assert len(train(Alphabet(4), 2, [symbols]).tables) == 21
    return frequencies


def model_roundtrip():
    model, symbols = fixture()
    encoded = pack_model(model)
    assert unpack_model(encoded) == model
    assert pack_model(train(Alphabet(4), 0, [symbols])) != encoded  # order is model identity
    for bad in (encoded[:-1], b'CDF1' + encoded[4:]):
        try:
            unpack_model(bad)
        except ValueError:
            continue
        raise AssertionError('invalid model accepted')
    return len(encoded)


def bit_roundtrip():
    model, symbols = fixture(51)
    frame = encode_frame(model, symbols)
    assert frame.bits % 8  # payload bits do not align to whole bytes
    assert decode_frame(model, unpack_frame(pack_frame(frame))) == symbols
    assert pack_frame(frame) == pack_frame(encode_frame(model, iter(symbols)))
    mid = encode_frame(model, symbols[17:], symbols[:17])
    assert decode_frame(model, mid) == symbols[17:]
    return [frame.symbols, frame.bits]


def sparse_alphabet():
    model = train(Alphabet(1), 3, [], precision=1)
    frame = encode_frame(model, [0] * 91)
    empty = encode_frame(model, [])
    assert frame.bits == empty.bits == 2 and decode_frame(model, frame) == (0,) * 91
    assert decode_frame(model, empty) == ()
    assert decode_frame(model, encode_frame(model, [0] * 5, [0] * 3)) == (0,) * 5
    try:
        encode_frame(model, [1])
    except ValueError:
        return frame.bits
    raise AssertionError('symbol outside alphabet encoded')


def frame_identity():
    model, symbols = fixture(2)
    framed = encode_frame(model, symbols[5:], symbols[:5])
    fresh = encode_frame(model, symbols[5:], ())
    assert framed.primer != fresh.primer  # same symbols, different history paths
    assert decode_frame(model, framed) == decode_frame(model, fresh) == symbols[5:]
    contenders = [train(Alphabet(4), 1, []), train(Alphabet(4), 2, [symbols])]
    for contender in contenders:
        try:
            decode_frame(contender, framed)
        except ValueError:
            continue
        raise AssertionError('frame decoded under another model')
    raw = bytearray(pack_frame(framed))
    raw[45] ^= 1  # low byte of the primer field
    try:
        unpack_frame(bytes(raw))
    except ValueError:
        pass
    else:
        raise AssertionError('tampered primer accepted')
    try:
        Frame(framed.symbols, framed.model_id, 4096, framed.bits, framed.payload)
    except ValueError:
        pass
    else:
        raise AssertionError('primer beyond context limit accepted')
    beyond = Frame(framed.symbols, framed.model_id, 5, framed.bits, framed.payload)
    try:
        decode_frame(model, beyond)
    except ValueError:
        return framed.primer
    raise AssertionError('primer outside model histories decoded')


def block_roundtrip():
    model, symbols = fixture(7)
    raw = write_archive(model, symbols, block_size=13)
    archive = open_archive(raw)
    assert decode_archive(archive) == symbols
    frames = inspect_archive(archive)
    assert tuple(row.symbols for row in frames) == (13, 13, 13, 13, 4)
    for index in range(len(frames)):
        offset = 13 * index
        block, history = symbols[offset:offset + 13], symbols[:offset]
        assert pack_frame(encode_frame(model, block, history)) == pack_frame(archive.frame(index))
    assert decode_frame(archive.model, archive.frame(3)) == symbols[39:52]  # any frame stands alone
    return [len(raw), [row.symbols for row in frames]]


def lazy_range():
    model, symbols = fixture(5)
    data = bytearray(write_archive(model, symbols, block_size=9))
    data[-1] ^= 1
    archive = open_archive(data)
    frames = decode_frames(archive, 1, 3)
    assert frames == (symbols[9:18], symbols[18:27])
    try:
        decode_frames(archive, 0, 99)
    except ValueError:
        pass
    else:
        raise AssertionError('frame range outside archive accepted')
    try:
        archive.frame(4)
    except ValueError:
        return [len(group) for group in frames]
    raise AssertionError('damaged last frame accepted')


def truncated_archive():
    model, symbols = fixture(1)
    raw = write_archive(model, symbols, block_size=3)
    for bad in (raw[:3], raw[:-1], raw + b'!'):
        try:
            open_archive(bad)
        except ValueError:
            continue
        raise AssertionError('malformed archive accepted')
    return len(raw)


def bill_bits():
    model, symbols = fixture(320)
    report = bit_budget(model, symbols)
    assert abs(report.payload_bits - report.expected_bits) < 3
    assert report.payload_bits < report.wire_bits < report.fixed_width_bits
    return [report.payload_bits, report.wire_bits, report.fixed_width_bits]


def precision_sweep():
    _, symbols = fixture(9)
    trials = precision_trials(Alphabet(4), 1, [symbols[:40]], symbols[40:], [4, 64, 256])
    assert trials[0].total_bits <= trials[-1].total_bits
    assert {trial.precision for trial in trials} == {4, 64, 256}
    try:
        precision_trials(Alphabet(4), 1, [symbols], symbols, [3])
    except ValueError:
        pass
    else:
        raise AssertionError('precision below alphabet size accepted')
    return [(trial.precision, trial.total_bits) for trial in trials]


WORKFLOWS = {work.__name__: work for work in (learned_tables, model_roundtrip, bit_roundtrip, sparse_alphabet,
    frame_identity, block_roundtrip, lazy_range, truncated_archive, bill_bits, precision_sweep)}

if __name__ == '__main__':
    selected = sys.argv[1:] or WORKFLOWS
    print(json.dumps({name: WORKFLOWS[name]() for name in selected}, allow_nan=False))
