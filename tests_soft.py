"""End-to-end checks for the soft mixture codec (not part of the package)."""
import random
import sys

sys.path.insert(0, '/workspace')

from cdfvault import (Alphabet, SoftModel, decode_soft_archive, decode_soft_frame,
                      decode_soft_frames, encode_soft_frame, inspect_soft_archive,
                      open_soft_archive, pack_soft_frame, pack_soft_model,
                      read_soft_frame, soft_bit_budget, soft_expected_bits, train_soft,
                      unpack_soft_frame, unpack_soft_model, unpack_weights,
                      write_soft_archive)
from cdfvault.soft_weights import WEIGHT_TOTAL, pack_weights, scale_vector
from cdfvault.soft_mixture import mixture_counts, mixture_table

random.seed(20261210)
ALPHABET = Alphabet(4)
CATEGORIES = 3
# Two true components with strongly different symbol preferences.
TRUE = [[0.70, 0.15, 0.10, 0.05],
        [0.05, 0.10, 0.70, 0.15],
        [0.20, 0.55, 0.15, 0.10]]


def draw(category):
    r = random.random()
    acc = 0.0
    for symbol, probability in enumerate(TRUE[category]):
        acc += probability
        if r < acc:
            return symbol
    return len(TRUE[category]) - 1


def make_records(n=1200):
    records = []
    for _ in range(n):
        category = random.randrange(CATEGORIES)
        # Recognizer posterior: mostly right, with soft leakage to neighbors.
        weights = [0.04, 0.04, 0.04]
        weights[category] = 0.92
        records.append((draw(category), weights))
    # Split raw records across three "endpoints"; nothing is hard-labeled.
    return [records[:400], records[400:800], records[800:]]


def check(condition, message):
    if not condition:
        raise AssertionError(message)
    print('  ok -', message)


def test_weights_canonical():
    print('weight canonicalization')
    units = scale_vector((0.1, 0.2, 0.7), 3)
    check(sum(units) == WEIGHT_TOTAL and all(u >= 1 for u in units), 'units sum to the fixed-point total')
    try:
        scale_vector((0.0, 0.0, 0.0), 3)
    except ValueError:
        pass
    else:
        raise AssertionError('all-zero vector accepted')
    packed = pack_weights([(1.0, 0.0, 0.0), (0.25, 0.25, 0.5)], 3)
    restored = unpack_weights(packed, 3)
    check(restored[0] == (WEIGHT_TOTAL, 0, 0) and sum(restored[1]) == WEIGHT_TOTAL,
          'packed/unpacked weight series round-trip')


def test_training():
    print('central MAP/EM training')
    records = make_records()
    model = train_soft(Alphabet(4), records, pseudo=1.0, precision=4096)
    check(isinstance(model, SoftModel) and model.categories == 3, 'soft model has three components')
    check(len(model.history) >= 2, f'EM iterated ({len(model.history)} steps)')
    check(all(model.history[i] + 1e-9 >= model.history[i - 1]
              for i in range(1, len(model.history))), 'objective never decreases')
    # Each component's mode should recover the true categorical preference.
    modes = [max(range(4), key=lambda s: model.tables[c].frequencies[s]) for c in range(3)]
    check(modes == [0, 2, 1], f'component modes recover the truth: {modes}')
    check(all(sum(t.frequencies) == 4096 and min(t.frequencies) >= 1 for t in model.tables),
          'quantized tables cover every symbol at the requested precision')
    wire = pack_soft_model(model)
    restored = unpack_soft_model(wire)
    check(restored.tables == model.tables and restored.precision == model.precision,
          'model serialization round-trips')
    try:
        unpack_soft_model(wire[:-2])
    except ValueError:
        pass
    else:
        raise AssertionError('truncated model accepted')
    return model, records


def test_frame_roundtrip(model):
    print('soft frame lossless round-trip, no registration')
    symbols = [draw(random.randrange(3)) for _ in range(500)]
    weights = [[0.8 if i % 3 == c else 0.1 for c in range(3)] for i in range(500)]
    frame = encode_soft_frame(model, symbols, weights)
    wire = pack_soft_frame(frame)
    recovered_wire = unpack_soft_frame(wire, model.categories)
    check(recovered_wire.weight_bytes == pack_weights(weights, 3), 'frame carries the probability series')
    decoded = decode_soft_frame(model, recovered_wire)
    check(decoded == tuple(symbols), 'all symbols recovered without pre-registered vectors')
    # Caller-supplied matching series is accepted; a mismatching one rejected.
    check(read_soft_frame(model, wire, weights) == tuple(symbols), 'matching external series accepted')
    tampered = [w[::-1] for w in weights]
    try:
        read_soft_frame(model, wire, tampered)
    except ValueError:
        pass
    else:
        raise AssertionError('mismatched supplied series accepted')


def test_mixture_math(model):
    print('deterministic integer mixture')
    weights = (0.2, 0.3, 0.5)
    counts = mixture_counts(model.tables, scale_vector(weights, 3))
    table = mixture_table(model.tables, scale_vector(weights, 3), model.precision)
    check(sum(table.frequencies) == model.precision and min(table.frequencies) >= 1,
          'mixture table is a valid full-cover CDF')
    check(len(counts) == 4, 'mixture spans the shared alphabet')
    # A hard one-hot weight selects its component table exactly.
    hard = mixture_table(model.tables, (WEIGHT_TOTAL, 0, 0), model.precision)
    check(hard.frequencies == model.tables[0].frequencies, 'one-hot vector selects its component')


def test_rejection(model):
    print('tampered or mis-routed probability series are rejected')
    symbols = [draw(i % 3) for i in range(120)]
    weights = [[0.9 if i % 3 == c else 0.05 for c in range(3)] for i in range(120)]
    wire = bytearray(pack_soft_frame(encode_soft_frame(model, symbols, weights)))

    def expect_reject(blob, label):
        try:
            read_soft_frame(model, bytes(blob))
        except ValueError:
            print('  ok -', label)
            return
        raise AssertionError(label)

    bad_weight = bytearray(wire)
    bad_weight[-8] ^= 0xFF  # inside the carried weight series
    expect_reject(bad_weight, 'flipped weight byte rejected')
    bad_payload = bytearray(wire)
    bad_payload[-6] ^= 0x01  # inside the arithmetic payload
    expect_reject(bad_payload, 'flipped payload byte rejected')
    expect_reject(wire[:-3], 'truncated frame rejected')
    expect_reject(wire + b'x', 'trailing garbage rejected')

    other = train_soft(Alphabet(4), make_records(200), precision=1024)
    try:
        decode_soft_frame(other, unpack_soft_frame(wire, model.categories))
    except ValueError:
        print('  ok - frame built under another model rejected')
    else:
        raise AssertionError('foreign model accepted')


def test_archive(model):
    print('self-contained archive, lazy frames and billing')
    symbols = [draw(random.randrange(3)) for _ in range(1000)]
    weights = [[0.85 if random.randrange(3) == c else 0.075 for c in range(3)]
               for _ in range(1000)]
    blob = write_soft_archive(model, symbols, weights, block_size=128)
    archive = open_soft_archive(blob)
    check(len(archive.spans) == 8, 'directory splits frames at the block boundary')
    check(decode_soft_archive(archive) == tuple(symbols), 'full archive decodes losslessly')
    visited = decode_soft_frames(archive, 2, 5)
    check(visited == tuple(tuple(symbols[i:i + 128]) for i in range(256, 640, 128)),
          'lazy range decodes only the requested frames')
    summaries = inspect_soft_archive(archive)
    check(all(row.weight_bytes > 0 for row in summaries), 'inspection reports carried series size')
    for bad in (blob[:3], blob[:-1], blob + b'zz'):
        try:
            open_soft_archive(bad)
        except ValueError:
            continue
        raise AssertionError('malformed archive accepted')
    print('  ok - truncated/extended archives rejected')

    budget = soft_bit_budget(model, symbols, weights)
    check(abs(budget.payload_bits - budget.expected_bits) < 5,
          f'actual payload bits track cross-entropy ({budget.payload_bits} vs {budget.expected_bits:.1f})')
    check(budget.wire_bits > budget.payload_bits and budget.weight_bits > 0,
          'billing counts frame overhead and the carried weight series')

    # With confident recognizer posteriors the mixture is far from uniform, so
    # the range-coded payload beats a fixed-width representation.
    confident_symbols, confident_weights = [], []
    for _ in range(1000):
        category = random.randrange(3)
        confident_symbols.append(draw(category))
        confident_weights.append([0.95 if c == category else 0.025 for c in range(3)])
    confident = soft_bit_budget(model, confident_symbols, confident_weights)
    check(confident.payload_bits < confident.fixed_width_bits,
          f'confident weights compress ({confident.payload_bits} < {confident.fixed_width_bits} fixed-width bits)')


def test_sparse():
    print('degenerate alphabet and empty frame')
    tiny = Alphabet(1)
    model = train_soft(tiny, [[(0, (1.0,))] * 50], pseudo=1.0, precision=16)
    frame = encode_soft_frame(model, [0] * 50, [(1.0,)] * 50)
    empty = encode_soft_frame(model, [], [])
    check(decode_soft_frame(model, unpack_soft_frame(pack_soft_frame(frame), 1)) == (0,) * 50,
          'single-symbol alphabet round-trips')
    check(decode_soft_frame(model, unpack_soft_frame(pack_soft_frame(empty), 1)) == ()
          and empty.bits == 2, 'empty frame keeps terminator overhead')


def test_prior_effect():
    print('positive pseudo-count prior regularizes unseen symbols')
    records = [[(0, (1.0, 0.0))] * 200]  # category 1 never observes anything
    model = train_soft(Alphabet(3), records, pseudo=2.0, precision=96)
    check(all(min(table.frequencies) >= 1 for table in model.tables),
          'unseen component still assigns positive mass to every symbol')


if __name__ == '__main__':
    test_weights_canonical()
    test_mixture_math(train_soft(Alphabet(4), make_records(300), precision=2048))
    trained, _ = test_training()
    test_frame_roundtrip(trained)
    test_rejection(trained)
    test_archive(trained)
    test_sparse()
    test_prior_effect()
    print('\nall soft codec checks passed')
