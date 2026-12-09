"""Count-vector aggregation and count-combination coding entry points."""

from .count_codec import (
    CountCode,
    count_code_efficiency,
    decode_count_combination,
    encode_count_combination,
    encode_count_payload,
    expected_count_bits,
)
from .group_counts import (
    CountShard,
    GroupCount,
    GroupCounts,
    GroupFrequency,
    WorkerReport,
    aggregate_group_counts,
    aggregate_worker_reports,
    as_count_vector,
    collect_group_counts,
    combine_group_counts,
    counts_from_symbols,
    group_count_map,
    merge_count_vectors,
    merge_counts,
)

aggregate_counts = aggregate_group_counts
collect_counts = aggregate_group_counts
combine_counts = aggregate_group_counts
merge_group_count_vectors = merge_count_vectors
counts_for_symbols = counts_from_symbols
symbol_counts = counts_from_symbols
encode_group_counts = encode_count_combination
decode_group_counts = decode_count_combination
encode_count_vector = encode_count_combination
decode_count_vector = decode_count_combination

__all__ = [
    'CountCode',
    'CountShard',
    'GroupCount',
    'GroupCounts',
    'GroupFrequency',
    'WorkerReport',
    'aggregate_group_counts',
    'aggregate_counts',
    'aggregate_worker_reports',
    'as_count_vector',
    'collect_group_counts',
    'collect_counts',
    'combine_group_counts',
    'combine_counts',
    'counts_from_symbols',
    'counts_for_symbols',
    'symbol_counts',
    'group_count_map',
    'merge_count_vectors',
    'merge_group_count_vectors',
    'merge_counts',
    'encode_count_combination',
    'encode_count_vector',
    'encode_group_counts',
    'encode_count_payload',
    'decode_count_combination',
    'decode_count_vector',
    'decode_group_counts',
    'expected_count_bits',
    'count_code_efficiency',
]
