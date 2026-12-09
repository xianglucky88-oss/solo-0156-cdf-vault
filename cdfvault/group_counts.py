"""Aggregation of group frequency shards from separate workers.

The archived unit is a complete group count vector.  A group may be reported by
several workers; every worker keeps its raw symbols locally and contributes
only quantized-symbol counts.  Aggregation is an exact element-wise sum.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable, Mapping, Sequence

from .alphabet import Alphabet


@dataclass(frozen=True, slots=True)
class GroupCounts:
    """Exact frequency vector for one named group."""

    group_id: Hashable
    counts: tuple[int, ...]
    worker_id: Hashable | None = None

    def __post_init__(self) -> None:
        counts = as_count_vector(self.counts)
        object.__setattr__(self, 'counts', counts)

    @property
    def total(self) -> int:
        return sum(self.counts)

    def __getitem__(self, index: int) -> int:
        return self.counts[index]


@dataclass(frozen=True, slots=True)
class CountShard:
    """A partial or complete count report from one worker."""

    group_id: Hashable
    counts: tuple[int, ...]
    worker_id: Hashable | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, 'counts', as_count_vector(self.counts))


# Domain aliases.
GroupFrequency = GroupCounts
GroupCount = GroupCounts
CountVector = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class WorkerReport:
    """All group count reports supplied by one worker endpoint."""

    worker_id: Hashable | None
    groups: tuple[GroupCounts, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        normalized = []
        for item in self.groups:
            if isinstance(item, GroupCounts):
                normalized.append(item)
            elif isinstance(item, CountShard):
                normalized.append(GroupCounts(item.group_id, item.counts, self.worker_id))
            elif isinstance(item, tuple) and len(item) == 2:
                group_id, counts = item
                normalized.append(GroupCounts(group_id, counts, self.worker_id))
            else:
                raise ValueError('worker groups must be (group_id, counts) records')
        object.__setattr__(self, 'groups', tuple(normalized))


def as_count_vector(value: Any, alphabet_size: int | None = None) -> tuple[int, ...]:
    """Validate and copy a nonnegative integer count vector."""

    if isinstance(value, (str, bytes, bytearray)):
        raise ValueError('counts must be a sequence of integers')
    if isinstance(value, Alphabet):
        raise ValueError('Alphabet is not a count vector')
    try:
        counts = tuple(value)
    except TypeError as exc:
        raise ValueError('counts must be a sequence of integers') from exc
    if not counts:
        raise ValueError('count vector must not be empty')
    if alphabet_size is not None and len(counts) != alphabet_size:
        raise ValueError('count vector length does not match alphabet size')
    for count in counts:
        if type(count) is not int or count < 0:
            raise ValueError('counts must be nonnegative integers')
    return counts


def counts_from_symbols(symbols: Iterable[int], alphabet: Alphabet | int) -> tuple[int, ...]:
    """Count quantized symbols in one raw symbol sequence."""

    size = alphabet.size if isinstance(alphabet, Alphabet) else alphabet
    if type(size) is not int or not 1 <= size <= 1 << 20:
        raise ValueError('invalid alphabet size')
    counts = [0] * size
    for symbol in symbols:
        if type(symbol) is not int or not 0 <= symbol < size:
            raise ValueError('symbol outside alphabet')
        counts[symbol] += 1
    return tuple(counts)


def merge_count_vectors(vectors: Iterable[Sequence[int]]) -> tuple[int, ...]:
    """Element-wise sum of count vectors belonging to one group."""

    iterator = iter(vectors)
    try:
        first = as_count_vector(next(iterator))
    except StopIteration as exc:
        raise ValueError('at least one count vector is required') from exc
    totals = list(first)
    for vector in iterator:
        current = as_count_vector(vector, len(totals))
        for i, value in enumerate(current):
            totals[i] += value
    return tuple(totals)


# A clear alias for callers describing the same reduction as merging reports.
merge_counts = merge_count_vectors


def _record_from_mapping(value: Mapping[Any, Any]) -> tuple[Hashable, tuple[int, ...], Hashable | None]:
    group_id = None
    for key in ('group_id', 'group', 'id', 'name'):
        if key in value:
            group_id = value[key]
            break
    if group_id is None:
        raise ValueError('count record mapping needs group_id/group/id')

    counts = None
    for key in ('counts', 'frequencies', 'frequency', 'vector', 'histogram', 'symbols_counts'):
        if key in value:
            counts = value[key]
            break
    if counts is None:
        raise ValueError('count record mapping needs counts/frequencies')

    worker_id = None
    for key in ('worker_id', 'worker', 'endpoint', 'source'):
        if key in value:
            worker_id = value[key]
            break
    return group_id, as_count_vector(counts), worker_id


def _is_count_vector(value: Any) -> bool:
    return (
        not isinstance(value, (str, bytes, bytearray, Mapping))
        and hasattr(value, '__iter__')
        and all(type(x) is int and x >= 0 for x in value)
    )


def iter_group_records(source: Any, *, default_group_id: Hashable = 0):
    """Yield ``(group_id, counts, worker_id)`` records from many input shapes."""

    if isinstance(source, GroupCounts):
        yield source.group_id, source.counts, source.worker_id
        return
    if isinstance(source, CountShard):
        yield source.group_id, source.counts, source.worker_id
        return
    if isinstance(source, WorkerReport):
        for group in source.groups:
            yield group.group_id, group.counts, group.worker_id or source.worker_id
        return

    if isinstance(source, Mapping):
        if any(key in source for key in ('group_id', 'group', 'id', 'name')) and any(
            key in source for key in ('counts', 'frequencies', 'frequency', 'vector', 'histogram')
        ):
            yield _record_from_mapping(source)
            return
        for group_id, value in source.items():
            if isinstance(value, GroupCounts):
                yield value.group_id, value.counts, value.worker_id
            elif isinstance(value, CountShard):
                yield value.group_id, value.counts, value.worker_id
            elif isinstance(value, WorkerReport):
                yield from iter_group_records(value)
            elif _is_count_vector(value):
                yield group_id, as_count_vector(value), None
            elif isinstance(value, (Mapping, tuple, list)):
                # A worker endpoint may map its id to a batch of records.
                yield from iter_group_records(value, default_group_id=group_id)
            else:
                yield group_id, as_count_vector(value), None
        return

    if _is_count_vector(source):
        yield default_group_id, tuple(source), None
        return

    if isinstance(source, (tuple, list)):
        # Explicit (group_id, counts) record.
        if len(source) == 2 and not isinstance(source[0], (tuple, list, Mapping)) and _is_count_vector(source[1]):
            yield source[0], as_count_vector(source[1]), None
            return
        # Explicit (group_id, record-mapping) record.
        if len(source) == 2 and isinstance(source[1], Mapping) and any(
            key in source[1] for key in ('counts', 'frequencies', 'frequency', 'vector', 'histogram')
        ):
            record = source[1]
            counts = next(record[key] for key in
                          ('counts', 'frequencies', 'frequency', 'vector', 'histogram') if key in record)
            worker_id = next((record[key] for key in ('worker_id', 'worker', 'endpoint', 'source')
                              if key in record), None)
            yield source[0], as_count_vector(counts), worker_id
            return
        # Explicit (worker_id, group_id, counts) shard.
        if len(source) == 3 and _is_count_vector(source[2]):
            yield source[1], as_count_vector(source[2]), source[0]
            return
        # (worker_id, {group_id: counts}) endpoint report.
        if len(source) == 2 and isinstance(source[1], Mapping):
            worker_id, groups = source
            for group_id, counts in groups.items():
                if isinstance(counts, Mapping) and any(
                    key in counts for key in ('counts', 'frequencies', 'frequency', 'vector', 'histogram')
                ):
                    mapped_group_id, vector, mapped_worker = _record_from_mapping(counts)
                    yield group_id, vector, mapped_worker or worker_id
                else:
                    yield group_id, as_count_vector(counts), worker_id
            return
        # Flatten a list of worker reports / record batches.
        for item in source:
            yield from iter_group_records(item, default_group_id=default_group_id)
        return

    try:
        iterator = iter(source)
    except TypeError as exc:
        raise ValueError('unsupported group count source') from exc
    for item in iterator:
        yield from iter_group_records(item, default_group_id=default_group_id)


def aggregate_group_counts(
    sources: Iterable[Any],
    alphabet_size: int | Alphabet | None = None,
    *,
    default_group_id: Hashable = 0,
) -> tuple[GroupCounts, ...]:
    """Merge all shards by group ID while preserving first-appearance order."""

    size = alphabet_size.size if isinstance(alphabet_size, Alphabet) else alphabet_size
    totals: dict[Hashable, list[int]] = {}
    workers: dict[Hashable, set[Hashable]] = {}
    order: list[Hashable] = []

    for group_id, counts, worker_id in iter_group_records(sources, default_group_id=default_group_id):
        vector = as_count_vector(counts, size)
        if size is None:
            size = len(vector)
        elif len(vector) != size:
            raise ValueError('all groups must use the same quantized alphabet')

        if group_id not in totals:
            totals[group_id] = [0] * size
            workers[group_id] = set()
            order.append(group_id)
        target = totals[group_id]
        for i, value in enumerate(vector):
            target[i] += value
        if worker_id is not None:
            workers[group_id].add(worker_id)

    if not order:
        raise ValueError('at least one complete group count is required')
    return tuple(
        GroupCounts(group_id, tuple(totals[group_id]), None)
        for group_id in order
    )


# Convenience aliases.
merge_group_counts = aggregate_group_counts
collect_group_counts = aggregate_group_counts
combine_group_counts = aggregate_group_counts
aggregate_worker_reports = aggregate_group_counts
collect_worker_counts = aggregate_group_counts
merge_worker_counts = aggregate_group_counts
build_group_counts = aggregate_group_counts
aggregate_count_vectors_by_group = aggregate_group_counts


def group_count_map(groups: Iterable[GroupCounts]) -> dict[Hashable, tuple[int, ...]]:
    return {group.group_id: group.counts for group in groups}


_SYMBOL_KEYS = ('symbols', 'symbol_sequence', 'sequence', 'raw_symbols', 'values')
_GROUP_KEYS = ('group_id', 'group', 'id', 'name')
_WORKER_KEYS = ('worker_id', 'worker', 'endpoint', 'source')


def _symbol_record_from_mapping(value: Mapping[Any, Any]) -> tuple[Hashable, tuple[int, ...], Hashable | None]:
    group_id = next((value[key] for key in _GROUP_KEYS if key in value), None)
    if group_id is None:
        raise ValueError('symbol record mapping needs group_id/group/id')
    symbols = next((value[key] for key in _SYMBOL_KEYS if key in value), None)
    if symbols is None:
        raise ValueError('symbol record mapping needs symbols/sequence')
    worker_id = next((value[key] for key in _WORKER_KEYS if key in value), None)
    return group_id, tuple(symbols), worker_id


def _is_integer_sequence(value: Any) -> bool:
    return (
        not isinstance(value, (str, bytes, bytearray, Mapping))
        and hasattr(value, '__iter__')
        and all(type(item) is int for item in value)
    )


def iter_symbol_records(source: Any, *, default_group_id: Hashable = 0):
    """Yield ``(group_id, raw_symbol_sequence, worker_id)`` records."""

    if isinstance(source, Mapping):
        if any(key in source for key in _GROUP_KEYS) and any(key in source for key in _SYMBOL_KEYS):
            yield _symbol_record_from_mapping(source)
            return
        for group_id, value in source.items():
            if isinstance(value, Mapping) and any(key in value for key in _SYMBOL_KEYS):
                mapped_group, symbols, worker = _symbol_record_from_mapping(value)
                yield group_id, symbols, worker
            elif isinstance(value, (tuple, list)) and value and isinstance(value[0], (tuple, list)):
                # Endpoint mapping to a batch of (group_id, symbols) records.
                yield from iter_symbol_records(value, default_group_id=group_id)
            else:
                yield group_id, value, None
        return

    if isinstance(source, (tuple, list)):
        # Explicit (group_id, raw symbol sequence).
        if (
            len(source) == 2
            and not isinstance(source[0], (tuple, list, Mapping))
            and _is_integer_sequence(source[1])
        ):
            yield source[0], source[1], None
            return
        # Explicit (group_id, symbol-record mapping).
        if len(source) == 2 and isinstance(source[1], Mapping) and any(
            key in source[1] for key in _SYMBOL_KEYS
        ):
            record = source[1]
            symbols = next(record[key] for key in _SYMBOL_KEYS if key in record)
            worker_id = next((record[key] for key in _WORKER_KEYS if key in record), None)
            yield source[0], tuple(symbols), worker_id
            return
        # Explicit (worker_id, group_id, raw symbol sequence).
        if len(source) == 3 and _is_integer_sequence(source[2]):
            yield source[1], source[2], source[0]
            return
        # Explicit (worker_id, {group_id: symbols}).
        if len(source) == 2 and isinstance(source[1], Mapping):
            worker_id, groups = source
            for group_id, symbols in groups.items():
                yield group_id, symbols, worker_id
            return
        # A worker endpoint may be (worker_id, [records...]).
        if len(source) == 2 and not isinstance(source[0], (tuple, list, Mapping)) and isinstance(source[1], (list, tuple)):
            yield from iter_symbol_records(source[1], default_group_id=source[0])
            return
        for item in source:
            yield from iter_symbol_records(item, default_group_id=default_group_id)
        return

    try:
        for item in iter(source):
            yield from iter_symbol_records(item, default_group_id=default_group_id)
    except TypeError as exc:
        raise ValueError('unsupported symbol report source') from exc


def aggregate_symbol_reports(
    sources: Iterable[Any],
    alphabet: Alphabet | int,
    *,
    default_group_id: Hashable = 0,
) -> tuple[GroupCounts, ...]:
    """Count raw symbol sequences from workers and merge same-group shards."""

    size = alphabet.size if isinstance(alphabet, Alphabet) else alphabet
    totals: dict[Hashable, list[int]] = {}
    order: list[Hashable] = []
    for group_id, symbols, _worker_id in iter_symbol_records(sources, default_group_id=default_group_id):
        vector = counts_from_symbols(symbols, size)
        if group_id not in totals:
            totals[group_id] = [0] * size
            order.append(group_id)
        for i, value in enumerate(vector):
            totals[group_id][i] += value
    if not order:
        raise ValueError('at least one symbol group is required')
    return tuple(GroupCounts(group_id, tuple(totals[group_id])) for group_id in order)


aggregate_symbol_groups = aggregate_symbol_reports
count_symbol_reports = aggregate_symbol_reports
