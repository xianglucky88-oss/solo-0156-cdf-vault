"""Count-combination archives with Dirichlet–multinomial model selection.

The public workflow is::

    groups = aggregate_group_counts(worker_reports)
    selection = select_dirichlet_model(candidates, groups)
    raw = write_count_archive(groups, selection)
    archive = open_count_archive(raw)
    exact_counts = read_group_counts(archive, group_id)

Every group payload is an independently readable arithmetic-coded count
combination under the selected candidate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping
from zlib import crc32

from .count_codec import decode_count_combination, encode_count_combination
from .count_wire import (
    CountGroupEntry,
    HEADER,
    build_directory,
    pack_candidates,
    pack_header,
    pack_key,
    parse_directory,
    parse_header,
    unpack_candidates,
)
from .dirichlet import (
    DirichletCandidate,
    ModelSelection,
    candidate_scores,
    normalize_candidates,
    select_dirichlet_model,
)
from .group_counts import (
    CountShard,
    GroupCounts,
    aggregate_group_counts,
    aggregate_symbol_reports,
    as_count_vector,
)


@dataclass(frozen=True, slots=True)
class CountGroupSummary:
    index: int
    group_id: Any
    total: int
    payload_bits: int
    payload_bytes: int
    payload_crc32: int


@dataclass(frozen=True, slots=True, init=False)
class CountArchive:
    data: bytes
    alphabet_size: int
    candidates: tuple[DirichletCandidate, ...]
    selected_index: int
    entries: tuple[CountGroupEntry, ...]
    payload_end: int
    id_index: dict[Any, int] = field(default_factory=dict, compare=False, repr=False)

    def __init__(
        self,
        data: bytes | bytearray | memoryview | None = None,
        alphabet_size: int | None = None,
        candidates: tuple[DirichletCandidate, ...] | None = None,
        selected_index: int | None = None,
        entries: tuple[CountGroupEntry, ...] | None = None,
        payload_end: int | None = None,
        id_index: dict[Any, int] | None = None,
    ):
        # Convenience form: CountArchive(raw_bytes) parses just like
        # open_count_archive(raw_bytes).
        if (
            isinstance(data, (bytes, bytearray, memoryview))
            and alphabet_size is None
            and candidates is None
            and selected_index is None
            and entries is None
            and payload_end is None
        ):
            parsed_data, info, parsed_candidates, parsed_entries, parsed_end = _parse_count_archive(data)
            object.__setattr__(self, 'data', parsed_data)
            object.__setattr__(self, 'alphabet_size', info['alphabet_size'])
            object.__setattr__(self, 'candidates', parsed_candidates)
            object.__setattr__(self, 'selected_index', info['selected_index'])
            object.__setattr__(self, 'entries', parsed_entries)
            object.__setattr__(self, 'payload_end', parsed_end)
            object.__setattr__(self, 'id_index', _id_index_for(parsed_entries))
            return

        if data is None or alphabet_size is None or candidates is None or selected_index is None or entries is None or payload_end is None:
            raise TypeError('CountArchive requires parsed fields or raw archive bytes')
        object.__setattr__(self, 'data', bytes(data))
        object.__setattr__(self, 'alphabet_size', alphabet_size)
        object.__setattr__(self, 'candidates', candidates)
        object.__setattr__(self, 'selected_index', selected_index)
        object.__setattr__(self, 'entries', entries)
        object.__setattr__(self, 'payload_end', payload_end)
        object.__setattr__(self, 'id_index', dict(id_index) if id_index is not None else {})

    @property
    def selected_candidate(self) -> DirichletCandidate:
        return self.candidates[self.selected_index]

    @property
    def selection(self) -> ModelSelection:
        """Recompute the ordered batch scores from the stored exact groups."""

        groups = self.decode_all()
        scores = candidate_scores(self.candidates, groups)
        return ModelSelection(
            candidates=self.candidates,
            index=self.selected_index,
            scores=scores,
            log_likelihood=scores[self.selected_index],
        )

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, group_id: Any) -> bool:
        return group_id in self.id_index

    def key_index(self, key: Any) -> int:
        if type(key) is int and not isinstance(key, bool):
            if key in self.id_index:
                return self.id_index[key]
            if -len(self.entries) <= key < 0:
                return key + len(self.entries)
            if 0 <= key < len(self.entries):
                return key
        if key in self.id_index:
            return self.id_index[key]
        raise KeyError(f'unknown count archive group: {key!r}')

    def group_at(self, index: int) -> GroupCounts:
        if type(index) is not int or isinstance(index, bool) or not 0 <= index < len(self.entries):
            raise IndexError('group index outside count archive')
        entry = self.entries[index]
        payload = self.data[entry.offset:entry.end]
        if len(payload) != entry.payload_length:
            raise ValueError('count group payload is truncated')
        if (crc32(payload) & 0xFFFFFFFF) != entry.crc32:
            raise ValueError(f'count group {index} payload checksum mismatch')
        counts = decode_count_combination(
            payload,
            entry.bits,
            entry.total,
            self.selected_candidate.alpha,
        )
        return GroupCounts(entry.group_id, counts)

    def get_group(self, group_id: Any) -> GroupCounts:
        return self.group_at(self.key_index(group_id))

    # Ergonomic aliases.
    read_group = get_group
    counts_for = get_group

    def __getitem__(self, key: Any) -> GroupCounts:
        return self.get_group(key)

    def keys(self) -> tuple[Any, ...]:
        return tuple(entry.group_id for entry in self.entries)

    def decode_all(self) -> tuple[GroupCounts, ...]:
        return tuple(self.group_at(index) for index in range(len(self.entries)))

    def summaries(self) -> tuple[CountGroupSummary, ...]:
        return tuple(
            CountGroupSummary(
                entry.index,
                entry.group_id,
                entry.total,
                entry.bits,
                entry.payload_length,
                entry.crc32,
            )
            for entry in self.entries
        )


def _normalize_archive_groups(groups: Iterable[Any]) -> tuple[GroupCounts, ...]:
    if isinstance(groups, GroupCounts):
        return (groups,)
    if isinstance(groups, CountShard):
        return (GroupCounts(groups.group_id, groups.counts, groups.worker_id),)
    if _is_plain_count_vector(groups):
        return (GroupCounts(0, tuple(groups)),)
    if isinstance(groups, Mapping) and any(key in groups for key in ('group_id', 'group', 'id')):
        group_id = groups.get('group_id', groups.get('group', groups.get('id')))
        counts = groups.get('counts', groups.get('frequencies', groups.get('vector')))
        if counts is None:
            raise ValueError('group mapping requires counts')
        return (GroupCounts(group_id, as_count_vector(counts)),)
    if (
        isinstance(groups, tuple)
        and len(groups) == 2
        and not isinstance(groups[0], (tuple, list, Mapping))
        and _is_plain_count_vector(groups[1])
    ):
        return (GroupCounts(groups[0], groups[1]),)

    try:
        raw = tuple(groups)
    except TypeError as exc:
        raise ValueError('groups must be an iterable of complete group counts') from exc
    if not raw:
        raise ValueError('at least one group is required')

    # A single bare count vector is one anonymous group.
    if len(raw) == 1 and _is_plain_count_vector(raw[0]):
        return (GroupCounts(0, raw[0]),)

    result = []
    all_plain_vectors = all(_is_plain_count_vector(item) for item in raw)
    if all_plain_vectors:
        return tuple(GroupCounts(index, vector) for index, vector in enumerate(raw))

    for index, item in enumerate(raw):
        if isinstance(item, GroupCounts):
            result.append(item)
        elif hasattr(item, 'group_id') and hasattr(item, 'counts'):
            result.append(GroupCounts(item.group_id, item.counts))
        elif isinstance(item, tuple) and len(item) == 2:
            group_id, counts = item
            result.append(GroupCounts(group_id, as_count_vector(counts)))
        elif isinstance(item, dict) and any(key in item for key in ('group_id', 'group', 'id')):
            group_id = item.get('group_id', item.get('group', item.get('id')))
            counts = item.get('counts', item.get('frequencies', item.get('vector')))
            if counts is None:
                raise ValueError('group mapping requires counts')
            result.append(GroupCounts(group_id, as_count_vector(counts)))
        else:
            # Otherwise treat each item as a count vector with positional id.
            result.append(GroupCounts(index, as_count_vector(item)))
    if not result:
        raise ValueError('at least one group is required')
    return tuple(result)


def _is_plain_count_vector(value: Any) -> bool:
    return (
        not isinstance(value, (str, bytes, bytearray, dict))
        and hasattr(value, '__iter__')
        and bool(tuple(value))
        and all(type(x) is int and x >= 0 for x in value)
    )


def _resolve_write_selection(
    candidates: Any,
    selected_index: int,
    selection: ModelSelection | None,
) -> tuple[tuple[DirichletCandidate, ...], int]:
    if selection is not None:
        if not isinstance(selection, ModelSelection):
            raise ValueError('selection must be a ModelSelection')
        return selection.candidates, selection.index

    if isinstance(candidates, ModelSelection):
        return candidates.candidates, candidates.index
    if isinstance(candidates, DirichletCandidate):
        return (candidates,), 0
    if candidates is None:
        raise ValueError('a selected Dirichlet candidate or selection is required')

    normalized = normalize_candidates(candidates)
    if isinstance(selected_index, bool) or type(selected_index) is not int:
        raise ValueError('selected_index must be an integer')
    if not 0 <= selected_index < len(normalized):
        raise ValueError('selected candidate index is outside candidate order')
    return normalized, selected_index


def write_count_archive(
    groups: Iterable[Any],
    candidates: Any = None,
    selected_index: int = 0,
    *,
    selection: ModelSelection | None = None,
) -> bytes:
    """Encode complete groups into a binary count-combination archive."""

    normalized_groups = _normalize_archive_groups(groups)
    normalized_candidates, index = _resolve_write_selection(candidates, selected_index, selection)
    selected = normalized_candidates[index]
    alphabet_size = len(selected.alpha)

    normalized_groups = tuple(
        GroupCounts(group.group_id, as_count_vector(group.counts, alphabet_size), group.worker_id)
        for group in normalized_groups
    )

    key_blobs = [pack_key(group.group_id) for group in normalized_groups]
    payloads = []
    bits_list = []
    for group in normalized_groups:
        code = encode_count_combination(group.counts, selected.alpha)
        payloads.append(code.payload)
        bits_list.append(code.bits)

    directory_length = 4 + sum(
        32 + 4 + len(key_blob)
        for key_blob in key_blobs
    )
    candidate_blob = pack_candidates(normalized_candidates)
    payload_start = HEADER.size + len(candidate_blob) + directory_length

    entries = []
    offset = payload_start
    for i, (group, key_blob, payload, bits) in enumerate(
        zip(normalized_groups, key_blobs, payloads, bits_list, strict=True)
    ):
        checksum = crc32(payload) & 0xFFFFFFFF
        entries.append(CountGroupEntry(
            index=i,
            group_id=group.group_id,
            total=group.total,
            bits=bits,
            offset=offset,
            payload_length=len(payload),
            crc32=checksum,
        ))
        offset += len(payload)

    directory_blob = build_directory(entries)
    if len(directory_blob) != directory_length:  # pragma: no cover - invariant
        raise RuntimeError('directory length calculation mismatch')

    header = pack_header(
        alphabet_size=alphabet_size,
        candidate_count=len(normalized_candidates),
        selected_index=index,
        group_count=len(normalized_groups),
        candidate_length=len(candidate_blob),
        directory_length=len(directory_blob),
    )
    return b''.join((header, candidate_blob, directory_blob, *payloads))


def _id_index_for(entries: tuple[CountGroupEntry, ...]) -> dict[Any, int]:
    id_index: dict[Any, int] = {}
    for entry in entries:
        if entry.group_id in id_index:
            raise ValueError(f'duplicate count archive group id: {entry.group_id!r}')
        id_index[entry.group_id] = entry.index
    return id_index


def _parse_count_archive(data: bytes | bytearray | memoryview):
    if isinstance(data, memoryview):
        data = data.tobytes()
    elif not isinstance(data, (bytes, bytearray)):
        raise ValueError('count archive must be bytes-like')
    data = bytes(data)

    info = parse_header(data)
    header_size = info['header_size']
    candidate_start = header_size
    candidate_end = candidate_start + info['candidate_length']
    directory_start = candidate_end
    directory_end = directory_start + info['directory_length']
    if directory_end > len(data):
        raise ValueError('count archive blocks extend past end of input')

    candidates = unpack_candidates(
        data[candidate_start:candidate_end],
        info['alphabet_size'],
    )
    if len(candidates) != info['candidate_count']:
        raise ValueError('candidate count mismatch')

    entries, payload_end = parse_directory(
        data[directory_start:directory_end],
        directory_end,
    )
    if len(entries) != info['group_count']:
        raise ValueError('group count mismatch')
    for entry in entries:
        if entry.end > len(data):
            raise ValueError('count group payload extends past end of input')
    if payload_end != len(data):
        raise ValueError('count archive has trailing or missing payload bytes')
    if info['selected_index'] >= len(candidates):
        raise ValueError('selected candidate index outside candidates')
    _id_index_for(entries)
    return data, info, candidates, entries, payload_end


def open_count_archive(data: bytes | bytearray | memoryview) -> CountArchive:
    """Parse and structurally validate a count archive.

    Payload CRCs and arithmetic decoding are deferred until a group is read.
    """

    parsed_data, info, candidates, entries, payload_end = _parse_count_archive(data)
    archive = CountArchive(
        parsed_data,
        info['alphabet_size'],
        candidates,
        info['selected_index'],
        entries,
        payload_end,
    )
    archive.id_index.update(_id_index_for(entries))
    return archive


def read_group_counts(archive: CountArchive | bytes | bytearray, group_id: Any) -> tuple[int, ...]:
    """Return the exact frequency vector of one independently selected group."""

    if isinstance(archive, (bytes, bytearray, memoryview)):
        archive = open_count_archive(archive)
    if not isinstance(archive, CountArchive):
        raise ValueError('archive must be a CountArchive')
    return archive.get_group(group_id).counts


def read_count_group(archive: CountArchive | bytes | bytearray, group_id: Any) -> GroupCounts:
    if isinstance(archive, (bytes, bytearray, memoryview)):
        archive = open_count_archive(archive)
    return archive.get_group(group_id)


def decode_count_archive(archive: CountArchive | bytes | bytearray) -> tuple[GroupCounts, ...]:
    """Decode every group in archive order."""

    if isinstance(archive, (bytes, bytearray, memoryview)):
        archive = open_count_archive(archive)
    if not isinstance(archive, CountArchive):
        raise ValueError('archive must be a CountArchive')
    return archive.decode_all()


def inspect_count_archive(archive: CountArchive | bytes | bytearray) -> tuple[CountGroupSummary, ...]:
    if isinstance(archive, (bytes, bytearray, memoryview)):
        archive = open_count_archive(archive)
    if not isinstance(archive, CountArchive):
        raise ValueError('archive must be a CountArchive')
    return archive.summaries()


def build_count_archive(
    sources: Iterable[Any],
    candidates: Iterable[Any],
    *,
    alphabet_size: int | None = None,
    default_group_id: Any = 0,
) -> bytes:
    """Aggregate worker shards, select a candidate, and write the archive."""

    groups = aggregate_group_counts(
        sources,
        alphabet_size=alphabet_size,
        default_group_id=default_group_id,
    )
    selection = select_dirichlet_model(candidates, groups)
    return write_count_archive(groups, selection)


def build_count_archive_from_symbols(
    symbol_sources: Iterable[Any],
    candidates: Iterable[Any],
    alphabet: Alphabet | int,
    *,
    default_group_id: Any = 0,
) -> bytes:
    """Count raw per-worker symbol sequences, then build the count archive."""

    groups = aggregate_symbol_reports(
        symbol_sources,
        alphabet,
        default_group_id=default_group_id,
    )
    selection = select_dirichlet_model(candidates, groups)
    return write_count_archive(groups, selection)


def build_count_archive_result(
    sources: Iterable[Any],
    candidates: Iterable[Any],
    *,
    alphabet_size: int | None = None,
    default_group_id: Any = 0,
) -> tuple[bytes, ModelSelection, tuple[GroupCounts, ...]]:
    """Same as :func:`build_count_archive`, also returning groups and selection."""

    groups = aggregate_group_counts(
        sources,
        alphabet_size=alphabet_size,
        default_group_id=default_group_id,
    )
    selection = select_dirichlet_model(candidates, groups)
    raw = write_count_archive(groups, selection)
    return raw, selection, groups


# Wire-oriented aliases.
CountArchiveReader = CountArchive
pack_count_archive = write_count_archive
create_count_archive = build_count_archive
save_count_archive = build_count_archive
load_count_archive = open_count_archive
read_count_archive = open_count_archive
unpack_count_archive = open_count_archive
fetch_group_counts = read_group_counts
get_group_counts = read_group_counts
count_archive_groups = decode_count_archive
summarize_count_archive = inspect_count_archive
build_symbol_count_archive = build_count_archive_from_symbols
create_symbol_count_archive = build_count_archive_from_symbols
write_count_combinations_archive = write_count_archive
read_count_combination = read_group_counts
get_count_group = read_count_group
