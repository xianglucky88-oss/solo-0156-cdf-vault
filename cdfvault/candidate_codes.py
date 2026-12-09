"""Candidate-list-aware shared coding for CDF Vault.

A candidate list is the side information available to the reader at one
position.  A shared codeword may therefore identify a group of original
symbols only when no candidate list contains two members of that group.

The optimizer pools every station first.  Station boundaries are not part of
the objective: the conflict graph and symbol counts are commutative sums over
the complete batch.  The exact optimizer is a subset dynamic program over
independent sets of the conflict graph.
"""

from dataclasses import dataclass
import json
from hashlib import sha256
from itertools import islice
from math import fsum, inf, log2
from struct import Struct, pack

from .blocks import pair_blocks
from .cdf import CDF
from .decoder import decode_payload
from .directory import build_directory, read_directory
from .encoder import encode_payload
from .frame import Frame
from .frame_wire import pack_frame, unpack_frame
from .inspection import FrameSummary
from .alphabet import Alphabet
from .limits import MAX_FRAMES, MAX_TOTAL
from .model import Model
from .model_wire import pack_model, unpack_model
from .quantization import quantize

CANDIDATE_ARCHIVE_MAGIC = b"CCV1"
CANDIDATE_MODEL_MAGIC = b"CCM1"
_ARCHIVE_HEADER = Struct(">4sII")
_MODEL_HEADER = Struct(">4sII")


def _is_plain_int(value):
    return type(value) is int


def canonical_candidate_list(candidates, alphabet_size):
    """Return the canonical, validated set of symbols in one candidate list."""
    if isinstance(candidates, (str, bytes, bytearray)):
        raise ValueError("candidate list must be a sequence of integer symbols")
    try:
        values = tuple(candidates)
    except TypeError as exc:
        raise ValueError("candidate list must be iterable") from exc
    if not values:
        raise ValueError("candidate list must not be empty")
    result = []
    seen = set()
    for symbol in values:
        if not _is_plain_int(symbol) or not 0 <= symbol < alphabet_size:
            raise ValueError("candidate list contains a symbol outside the alphabet")
        if symbol not in seen:
            seen.add(symbol)
            result.append(symbol)
    return tuple(sorted(result))


def _canonical_digest_list(candidates):
    if isinstance(candidates, (str, bytes, bytearray)):
        raise ValueError("candidate list must be a sequence of integer symbols")
    values = tuple(candidates)
    if not values:
        raise ValueError("candidate list must not be empty")
    result = sorted(set(values))
    if any(not _is_plain_int(symbol) or symbol < 0 for symbol in result):
        raise ValueError("candidate list contains an invalid symbol")
    return tuple(result)


def candidate_digest(candidate_lists):
    """Bind an ordered per-position candidate-list stream to a frame."""
    digest = sha256()
    for candidates in candidate_lists:
        canonical = _canonical_digest_list(candidates)
        digest.update(pack(">I", len(canonical)))
        for symbol in canonical:
            # Original alphabet size is bounded by MAX_TOTAL, so uint32 is safe.
            digest.update(pack(">I", symbol))
    return digest.digest()


@dataclass(frozen=True, slots=True)
class PooledCandidateBatch:
    alphabet_size: int
    counts: tuple[int, ...]
    adjacency: tuple[int, ...]
    position_lists: tuple[tuple[int, ...], ...]
    constraints: tuple[tuple[int, ...], ...]
    total: int


def _station_pairs(station):
    if isinstance(station, dict):
        try:
            return tuple(station["symbols"]), tuple(station["candidate_lists"])
        except KeyError as exc:
            raise ValueError("station mapping requires symbols and candidate_lists") from exc
    try:
        symbols, candidate_lists = station
    except (TypeError, ValueError) as exc:
        raise ValueError("each station must be (symbols, candidate_lists)") from exc
    return tuple(symbols), tuple(candidate_lists)


def pool_candidate_stations(alphabet_size, stations):
    """Aggregate all station samples into counts and a candidate conflict graph."""
    alphabet = Alphabet(alphabet_size)
    counts = [0] * alphabet.size
    adjacency = [0] * alphabet.size
    position_lists = []

    for station in stations:
        symbols, candidate_lists = _station_pairs(station)
        if len(symbols) != len(candidate_lists):
            raise ValueError("symbol and candidate-list counts differ in a station")
        for symbol, candidates in zip(symbols, candidate_lists, strict=True):
            original = alphabet.validate(symbol)
            canonical = canonical_candidate_list(candidates, alphabet.size)
            if original not in canonical:
                raise ValueError("observed symbol is not allowed by its candidate list")
            counts[original] += 1
            position_lists.append(canonical)

            clique_mask = 0
            for member in canonical:
                clique_mask |= 1 << member
            for member in canonical:
                adjacency[member] |= clique_mask ^ (1 << member)

    constraints = tuple(sorted(set(position_lists)))
    return PooledCandidateBatch(
        alphabet.size,
        tuple(counts),
        tuple(adjacency),
        tuple(position_lists),
        constraints,
        sum(counts),
    )


def empirical_entropy(class_counts, total):
    if total == 0:
        return 0.0
    value = -fsum(
        (weight / total) * log2(weight / total)
        for weight in class_counts
        if weight > 0
    )
    return 0.0 if value == 0.0 else value


def _mapping_from_partition(partition, alphabet_size, *, require_full=False):
    mapping = [-1] * alphabet_size
    for code, block in enumerate(partition):
        bits = block
        while bits:
            bit = bits & -bits
            symbol = bit.bit_length() - 1
            mapping[symbol] = code
            bits -= bit
    if require_full and any(code < 0 for code in mapping):
        raise ValueError("partition does not cover the alphabet")
    return tuple(mapping)


def _block_compatible(left, right, adjacency):
    bits = left
    while bits:
        bit = bits & -bits
        symbol = bit.bit_length() - 1
        if adjacency[symbol] & right:
            return False
        bits -= bit
    return True


def _weight_score(weight):
    return weight * log2(weight) if weight > 0 else 0.0


def _partition_from_choice(mask, choice):
    blocks = []
    while mask:
        block = choice[mask]
        blocks.append(block)
        mask ^= block
    return tuple(blocks)


def _exact_partition(counts, adjacency):
    """Exact minimum-entropy partition via independent-set subset DP."""
    size = len(counts)
    mask_count = 1 << size
    independent = bytearray(mask_count)
    weights = [0] * mask_count
    independent[0] = 1

    for mask in range(1, mask_count):
        lowest_bit = mask & -mask
        lowest = lowest_bit.bit_length() - 1
        remainder = mask ^ lowest_bit
        weights[mask] = weights[remainder] + counts[lowest]
        independent[mask] = int(
            bool(independent[remainder]) and (adjacency[lowest] & remainder) == 0
        )

    scores = [_weight_score(weight) for weight in weights]
    best_score = [-inf] * mask_count
    choice = [0] * mask_count
    best_class_count = [0] * mask_count
    best_mapping = [None] * mask_count
    best_score[0] = 0.0

    full_mask = mask_count - 1
    for mask in range(1, mask_count):
        lowest_bit = mask & -mask
        remainder = mask ^ lowest_bit
        subset = remainder

        while True:
            block = subset | lowest_bit
            if independent[block]:
                remaining = mask ^ block
                base_score = best_score[remaining]
                if base_score != -inf:
                    score = base_score + scores[block]
                    class_count = 1 + best_class_count[remaining]
                    current_score = best_score[mask]
                    accept = current_score == -inf
                    accepted_mapping = None

                    if not accept and score > current_score:
                        accept = True
                    elif not accept and score == current_score:
                        current_count = best_class_count[mask]
                        if class_count < current_count:
                            accept = True
                        elif class_count == current_count:
                            candidate_partition = (
                                block,
                            ) + _partition_from_choice(remaining, choice)
                            candidate_mapping = _mapping_from_partition(
                                candidate_partition, size
                            )
                            current_mapping = best_mapping[mask]
                            if current_mapping is None:
                                current_partition = _partition_from_choice(mask, choice)
                                current_mapping = _mapping_from_partition(
                                    current_partition, size
                                )
                            if candidate_mapping < current_mapping:
                                accept = True
                                accepted_mapping = candidate_mapping

                    if accept:
                        best_score[mask] = score
                        choice[mask] = block
                        best_class_count[mask] = class_count
                        best_mapping[mask] = accepted_mapping
            if subset == 0:
                break
            subset = (subset - 1) & remainder

    partition = _partition_from_choice(full_mask, choice)
    if not partition:
        raise RuntimeError("candidate partition optimization failed")
    mapping = _mapping_from_partition(partition, size, require_full=True)
    classes = tuple(
        tuple(symbol for symbol in range(size) if block & (1 << symbol))
        for block in partition
    )
    class_counts = tuple(sum(counts[symbol] for symbol in cls) for cls in classes)
    return mapping, classes, class_counts, empirical_entropy(class_counts, sum(counts)), True, "subset-dp-exact"


def _greedy_partition(counts, adjacency):
    """Deterministic convex-gain merge plus one-vertex local refinement."""
    size = len(counts)
    blocks = [1 << symbol for symbol in range(size)]
    weights = list(counts)

    while True:
        active = [index for index, block in enumerate(blocks) if block is not None]
        chosen = None
        chosen_gain = -inf
        chosen_key = None

        for position, left_index in enumerate(active):
            for right_index in active[position + 1:]:
                left = blocks[left_index]
                right = blocks[right_index]
                if not _block_compatible(left, right, adjacency):
                    continue
                gain = (
                    _weight_score(weights[left_index] + weights[right_index])
                    - _weight_score(weights[left_index])
                    - _weight_score(weights[right_index])
                )
                left_min = (left & -left).bit_length() - 1
                right_min = (right & -right).bit_length() - 1
                pair_key = (min(left_min, right_min), max(left_min, right_min))
                if (
                    chosen is None
                    or gain > chosen_gain
                    or (gain == chosen_gain and pair_key < chosen_key)
                ):
                    chosen = (left_index, right_index)
                    chosen_gain = gain
                    chosen_key = pair_key

        if chosen is None:
            break
        left_index, right_index = chosen
        left_min = (blocks[left_index] & -blocks[left_index]).bit_length() - 1
        right_min = (blocks[right_index] & -blocks[right_index]).bit_length() - 1
        if right_min < left_min:
            left_index, right_index = right_index, left_index
        blocks[left_index] |= blocks[right_index]
        weights[left_index] += weights[right_index]
        blocks[right_index] = None
        weights[right_index] = 0

    partition = [block for block in blocks if block is not None]
    partition.sort(key=lambda block: (block & -block).bit_length() - 1)

    # Deterministic local refinement: move one symbol to another compatible class.
    changed = True
    while changed:
        changed = False
        class_weights = [
            sum(counts[symbol] for symbol in range(size) if block & (1 << symbol))
            for block in partition
        ]
        for symbol in range(size):
            bit = 1 << symbol
            current_class = next(
                index for index, block in enumerate(partition) if block & bit
            )
            best_move = None
            best_delta = 0.0
            symbol_weight = counts[symbol]
            for destination, block in enumerate(partition):
                if destination == current_class or adjacency[symbol] & block:
                    continue
                old_weight = class_weights[current_class]
                new_weight = class_weights[destination]
                delta = (
                    _weight_score(new_weight + symbol_weight)
                    - _weight_score(new_weight)
                    + _weight_score(old_weight - symbol_weight)
                    - _weight_score(old_weight)
                )
                if delta > best_delta + 1e-12:
                    best_delta = delta
                    best_move = destination
            if best_move is not None:
                old_block = partition[current_class] ^ bit
                partition[current_class] = old_block
                partition[best_move] |= bit
                if old_block == 0:
                    partition.pop(current_class)
                partition.sort(key=lambda block: (block & -block).bit_length() - 1)
                changed = True
                break

    mapping = _mapping_from_partition(tuple(partition), size, require_full=True)
    classes = tuple(
        tuple(symbol for symbol in range(size) if block & (1 << symbol))
        for block in partition
    )
    class_counts = tuple(sum(counts[symbol] for symbol in cls) for cls in classes)
    return mapping, classes, class_counts, empirical_entropy(class_counts, sum(counts)), False, "greedy-merge-local"


def optimize_candidate_mapping(counts, adjacency, *, method="auto", exact_limit=16):
    counts = tuple(counts)
    adjacency = tuple(adjacency)
    if not counts or any(not _is_plain_int(value) or value < 0 for value in counts):
        raise ValueError("counts must be nonnegative integers")
    if len(adjacency) != len(counts):
        raise ValueError("counts and adjacency must cover the same alphabet")
    if type(exact_limit) is not int or exact_limit < 1:
        raise ValueError("exact_limit must be a positive integer")
    if method not in {"auto", "exact", "greedy"}:
        raise ValueError("method must be auto, exact, or greedy")
    if method == "greedy" or (method == "auto" and len(counts) > exact_limit):
        return _greedy_partition(counts, adjacency)
    return _exact_partition(counts, adjacency)


@dataclass(frozen=True, slots=True)
class CandidateCodeModel:
    """A pooled shared-code mapping plus the arithmetic model for code classes."""

    alphabet: Alphabet
    mapping: tuple[int, ...]
    classes: tuple[tuple[int, ...], ...]
    symbol_counts: tuple[int, ...]
    class_counts: tuple[int, ...]
    entropy_bits: float
    precision: int
    code_model: Model
    optimizer: str
    optimal: bool
    constraints: tuple[tuple[int, ...], ...] = ()

    def __post_init__(self):
        if not isinstance(self.alphabet, Alphabet):
            raise ValueError("alphabet must be an Alphabet")
        size = self.alphabet.size
        if (
            len(self.mapping) != size
            or any(not _is_plain_int(code) or not 0 <= code < len(self.classes)
                   for code in self.mapping)
        ):
            raise ValueError("mapping does not bind every alphabet symbol to a class")
        if not self.classes or len(self.classes) > size:
            raise ValueError("candidate code classes are invalid")
        covered = set()
        for code, cls in enumerate(self.classes):
            if not cls or any(not _is_plain_int(s) or not 0 <= s < size for s in cls):
                raise ValueError("candidate class contains an invalid symbol")
            if len(set(cls)) != len(cls):
                raise ValueError("candidate class contains duplicate symbols")
            covered.update(cls)
            for symbol in cls:
                if self.mapping[symbol] != code:
                    raise ValueError("mapping and classes disagree")
        if covered != set(range(size)):
            raise ValueError("candidate classes must partition the alphabet")
        if len(self.symbol_counts) != size or any(
            not _is_plain_int(count) or count < 0 for count in self.symbol_counts
        ):
            raise ValueError("symbol counts are invalid")
        expected_class_counts = tuple(
            sum(self.symbol_counts[symbol] for symbol in cls) for cls in self.classes
        )
        if self.class_counts != expected_class_counts:
            raise ValueError("class counts do not match symbol counts")
        if not isinstance(self.entropy_bits, float) or self.entropy_bits < 0:
            raise ValueError("entropy must be a nonnegative float")
        if (
            not _is_plain_int(self.precision)
            or not len(self.classes) <= self.precision <= MAX_TOTAL
        ):
            raise ValueError("precision cannot represent every code class")
        if (
            not isinstance(self.code_model, Model)
            or self.code_model.alphabet.size != len(self.classes)
            or len(self.code_model.tables) != 1
            or len(self.code_model.tables[0].frequencies) != len(self.classes)
            or self.code_model.tables[0].total != self.precision
        ):
            raise ValueError("code_model must be a one-table quantized class model")
        if not isinstance(self.optimizer, str) or not self.optimizer:
            raise ValueError("optimizer name is required")
        if type(self.optimal) is not bool:
            raise ValueError("optimal must be a bool")
        constraints = tuple(tuple(candidates) for candidates in self.constraints)
        object.__setattr__(self, "constraints", constraints)

    def class_of(self, symbol):
        return self.mapping[self.alphabet.validate(symbol)]

    def resolve(self, code, candidates):
        """Resolve a decoded shared code using the reader's candidate list."""
        if not _is_plain_int(code) or not 0 <= code < len(self.classes):
            raise ValueError("shared code outside model")
        allowed = set(canonical_candidate_list(candidates, self.alphabet.size))
        members = tuple(symbol for symbol in self.classes[code] if symbol in allowed)
        if len(members) != 1:
            raise ValueError("candidate list does not uniquely identify the symbol")
        return members[0]

    def digest(self):
        return sha256(pack_candidate_model(self)).digest()


def learn_candidate_codes(
    alphabet,
    stations,
    *,
    precision=None,
    method="auto",
    exact_limit=16,
):
    """Learn the entropy-optimal shared mapping from pooled station samples.

    ``stations`` follows the same shape as ``cdfvault.train``: each item is
    ``(symbols, candidate_lists)``.  Candidate lists are per position and
    contain the original symbols allowed there.
    """
    alphabet = alphabet if isinstance(alphabet, Alphabet) else Alphabet(alphabet)
    pooled = pool_candidate_stations(alphabet.size, stations)
    (
        mapping,
        classes,
        class_counts,
        entropy,
        optimal,
        optimizer,
    ) = optimize_candidate_mapping(
        pooled.counts,
        pooled.adjacency,
        method=method,
        exact_limit=exact_limit,
    )
    if precision is None:
        precision = max(4096, len(classes))
    if not _is_plain_int(precision) or not len(classes) <= precision <= MAX_TOTAL:
        raise ValueError("precision cannot represent every code class")
    frequencies = quantize(class_counts, precision)
    code_model = Model(Alphabet(len(classes)), (CDF(frequencies),))
    return CandidateCodeModel(
        alphabet=alphabet,
        mapping=mapping,
        classes=classes,
        symbol_counts=pooled.counts,
        class_counts=class_counts,
        entropy_bits=entropy,
        precision=precision,
        code_model=code_model,
        optimizer=optimizer,
        optimal=optimal,
        constraints=pooled.constraints,
    )


# Backward-friendly descriptive aliases.
learn_shared_code = learn_candidate_codes
SharedCodeModel = CandidateCodeModel


def encode_candidate_frame(model, symbols, candidate_lists):
    """Encode original symbols through the shared class code."""
    if not isinstance(model, CandidateCodeModel):
        raise ValueError("model must be a CandidateCodeModel")
    symbols = tuple(model.alphabet.validate(symbol) for symbol in symbols)
    candidate_stream = tuple(candidate_lists)
    if len(candidate_stream) != len(symbols):
        raise ValueError("symbol and candidate-list counts differ")

    normalized_lists = []
    for symbol, candidates in zip(symbols, candidate_stream, strict=True):
        canonical = canonical_candidate_list(candidates, model.alphabet.size)
        if symbol not in canonical:
            raise ValueError("observed symbol is outside its candidate list")
        seen_classes = set()
        for member in canonical:
            code = model.mapping[member]
            if code in seen_classes:
                raise ValueError("candidate list contains symbols with one shared code")
            seen_classes.add(code)
        normalized_lists.append(canonical)

    classes = tuple(model.mapping[symbol] for symbol in symbols)
    payload, bits = encode_payload(
        model.code_model, classes, (0,) * len(classes)
    )
    return Frame(
        len(symbols),
        model.digest(),
        candidate_digest(normalized_lists),
        bits,
        payload,
    )


def decode_candidate_frame(model, frame, candidate_lists):
    """Decode one candidate frame and resolve classes with its candidate lists."""
    if not isinstance(model, CandidateCodeModel):
        raise ValueError("model must be a CandidateCodeModel")
    candidate_stream = tuple(candidate_lists)
    if len(candidate_stream) != frame.symbols:
        raise ValueError("candidate-list count does not match frame")
    normalized_lists = [
        canonical_candidate_list(candidates, model.alphabet.size)
        for candidates in candidate_stream
    ]
    if frame.context_id != candidate_digest(normalized_lists):
        raise ValueError("candidate-list stream differs from frame identity")
    if frame.model_id != model.digest():
        raise ValueError("candidate frame uses another code model")

    classes = decode_payload(
        model.code_model, frame.payload, frame.bits, (0,) * frame.symbols
    )
    canonical_payload = encode_payload(
        model.code_model, classes, (0,) * frame.symbols
    )
    if canonical_payload != (frame.payload, frame.bits):
        raise ValueError("noncanonical candidate arithmetic payload")

    symbols = []
    for code, candidates in zip(classes, normalized_lists, strict=True):
        symbols.append(model.resolve(code, candidates))
    return tuple(symbols)


@dataclass(frozen=True, slots=True)
class CandidateArchive:
    model: CandidateCodeModel
    spans: tuple[tuple[int, int], ...]
    data: bytes

    def frame(self, index):
        if type(index) is not int or not 0 <= index < len(self.spans):
            raise IndexError("frame index outside candidate archive")
        start, end = self.spans[index]
        return unpack_frame(memoryview(self.data)[start:end])


def pack_candidate_model(model):
    """Serialize the shared mapping, statistics, and inner CDF model."""
    if not isinstance(model, CandidateCodeModel):
        raise ValueError("model must be a CandidateCodeModel")
    metadata = {
        "format": "candidate-code-model/1",
        "alphabet_size": model.alphabet.size,
        "mapping": list(model.mapping),
        "classes": [list(cls) for cls in model.classes],
        "symbol_counts": list(model.symbol_counts),
        "class_counts": list(model.class_counts),
        "entropy_bits": model.entropy_bits,
        "precision": model.precision,
        "optimizer": model.optimizer,
        "optimal": model.optimal,
        "constraints": [list(candidates) for candidates in model.constraints],
    }
    metadata_bytes = json_dumps(metadata).encode("utf-8")
    model_bytes = pack_model(model.code_model)
    return (
        _MODEL_HEADER.pack(
            CANDIDATE_MODEL_MAGIC, len(metadata_bytes), len(model_bytes)
        )
        + metadata_bytes
        + model_bytes
    )


def json_dumps(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def unpack_candidate_model(data):
    raw = bytes(data)
    if len(raw) < _MODEL_HEADER.size:
        raise ValueError("truncated candidate model header")
    magic, metadata_size, model_size = _MODEL_HEADER.unpack_from(raw)
    if magic != CANDIDATE_MODEL_MAGIC:
        raise ValueError("unsupported candidate model magic")
    metadata_start = _MODEL_HEADER.size
    model_start = metadata_start + metadata_size
    end = model_start + model_size
    if end != len(raw):
        raise ValueError("candidate model length mismatch")
    try:
        metadata = json.loads(raw[metadata_start:model_start].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid candidate model metadata") from exc
    code_model = unpack_model(raw[model_start:end])
    return CandidateCodeModel(
        alphabet=Alphabet(metadata["alphabet_size"]),
        mapping=tuple(metadata["mapping"]),
        classes=tuple(tuple(cls) for cls in metadata["classes"]),
        symbol_counts=tuple(metadata["symbol_counts"]),
        class_counts=tuple(metadata["class_counts"]),
        entropy_bits=float(metadata["entropy_bits"]),
        precision=int(metadata["precision"]),
        code_model=code_model,
        optimizer=str(metadata["optimizer"]),
        optimal=bool(metadata["optimal"]),
        constraints=tuple(tuple(cls) for cls in metadata.get("constraints", ())),
    )


def write_candidate_archive(
    model, symbols, candidate_lists, *, block_size=1024
):
    """Write a block-framed archive containing a candidate shared-code model."""
    if not isinstance(model, CandidateCodeModel):
        raise ValueError("model must be a CandidateCodeModel")
    packed_frames = []
    for block_symbols, block_lists in pair_blocks(
        symbols, candidate_lists, block_size
    ):
        if len(packed_frames) >= MAX_FRAMES:
            raise ValueError("too many candidate frames")
        frame = encode_candidate_frame(model, block_symbols, block_lists)
        packed_frames.append(pack_frame(frame))

    model_blob = pack_candidate_model(model)
    directory = build_directory(tuple(map(len, packed_frames)))
    return b"".join(
        (
            _ARCHIVE_HEADER.pack(
                CANDIDATE_ARCHIVE_MAGIC, len(model_blob), len(packed_frames)
            ),
            model_blob,
            directory,
            *packed_frames,
        )
    )


def open_candidate_archive(data):
    raw = bytes(data)
    if len(raw) < _ARCHIVE_HEADER.size:
        raise ValueError("truncated candidate archive header")
    magic, model_size, frame_count = _ARCHIVE_HEADER.unpack_from(raw)
    if magic != CANDIDATE_ARCHIVE_MAGIC:
        raise ValueError("invalid candidate archive header")
    model_start = _ARCHIVE_HEADER.size
    model_stop = model_start + model_size
    if model_stop > len(raw):
        raise ValueError("candidate model range outside archive")
    model = unpack_candidate_model(raw[model_start:model_stop])
    spans = read_directory(memoryview(raw), model_stop, frame_count)
    return CandidateArchive(model, spans, raw)


def decode_candidate_archive(archive, candidate_lists):
    """Decode every frame using one flattened per-position candidate stream."""
    if not isinstance(archive, CandidateArchive):
        raise ValueError("archive must be a CandidateArchive")
    candidate_iterator = iter(candidate_lists)
    output = []
    for index in range(len(archive.spans)):
        frame = archive.frame(index)
        frame_lists = tuple(islice(candidate_iterator, frame.symbols))
        if len(frame_lists) != frame.symbols:
            raise ValueError("candidate-list count does not match archive")
        output.extend(decode_candidate_frame(archive.model, frame, frame_lists))
    sentinel = object()
    if next(candidate_iterator, sentinel) is not sentinel:
        raise ValueError("extra candidate lists for archive")
    return tuple(output)


def decode_candidate_frames(archive, start, stop, candidate_provider):
    """Lazily decode a range of candidate frames via a list provider."""
    if not isinstance(archive, CandidateArchive):
        raise ValueError("archive must be a CandidateArchive")
    if type(start) is not int or type(stop) is not int:
        raise ValueError("frame range indices must be integers")
    if not 0 <= start <= stop <= len(archive.spans):
        raise ValueError("candidate frame range outside archive")
    values = []
    for index in range(start, stop):
        frame = archive.frame(index)
        candidate_lists = candidate_provider(index, frame.symbols)
        values.append(
            decode_candidate_frame(archive.model, frame, candidate_lists)
        )
    return tuple(values)


def inspect_candidate_archive(archive):
    """Return frame summaries for a candidate archive."""
    if not isinstance(archive, CandidateArchive):
        raise ValueError("archive must be a CandidateArchive")
    expected_model = archive.model.digest()
    summaries = []
    for index, (start, end) in enumerate(archive.spans):
        frame = archive.frame(index)
        if frame.model_id != expected_model:
            raise ValueError(f"candidate frame {index} uses another code model")
        summaries.append(
            FrameSummary(
                index,
                frame.symbols,
                frame.bits,
                end - start,
                frame.context_id.hex(),
            )
        )
    return tuple(summaries)
