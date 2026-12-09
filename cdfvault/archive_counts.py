"""Alternative module name for the count-combination archive API."""

from .count_archive import (
    CountArchive,
    CountGroupSummary,
    build_count_archive,
    build_count_archive_from_symbols,
    build_count_archive_result,
    create_count_archive,
    decode_count_archive,
    fetch_group_counts,
    get_group_counts,
    inspect_count_archive,
    load_count_archive,
    open_count_archive,
    pack_count_archive,
    read_count_group,
    read_group_counts,
    save_count_archive,
    summarize_count_archive,
    unpack_count_archive,
    write_count_archive,
)
from .dirichlet import DirichletCandidate, ModelSelection, select_dirichlet_model
from .group_counts import GroupCounts, aggregate_group_counts, aggregate_symbol_reports

CountCombinationArchive = CountArchive
CountFrequencyArchive = CountArchive
CalibrationCountArchive = CountArchive
build_count_frequency_archive = build_count_archive
write_count_frequency_archive = write_count_archive
open_count_frequency_archive = open_count_archive
build_symbol_frequency_archive = build_count_archive_from_symbols
aggregate_symbol_count_groups = aggregate_symbol_reports
read_frequency_counts = read_group_counts
get_exact_group_counts = read_group_counts
select_count_model = select_dirichlet_model
aggregate_count_groups = aggregate_group_counts

__all__ = [
    'CountArchive',
    'CountCombinationArchive',
    'CountFrequencyArchive',
    'CalibrationCountArchive',
    'CountGroupSummary',
    'DirichletCandidate',
    'GroupCounts',
    'ModelSelection',
    'aggregate_count_groups',
    'aggregate_group_counts',
    'aggregate_symbol_count_groups',
    'aggregate_symbol_reports',
    'build_count_archive',
    'build_count_archive_from_symbols',
    'build_count_archive_result',
    'build_count_frequency_archive',
    'build_symbol_frequency_archive',
    'create_count_archive',
    'decode_count_archive',
    'fetch_group_counts',
    'get_group_counts',
    'get_exact_group_counts',
    'inspect_count_archive',
    'load_count_archive',
    'open_count_archive',
    'open_count_frequency_archive',
    'pack_count_archive',
    'read_count_group',
    'read_group_counts',
    'read_frequency_counts',
    'save_count_archive',
    'select_count_model',
    'summarize_count_archive',
    'unpack_count_archive',
    'write_count_archive',
    'write_count_frequency_archive',
]
