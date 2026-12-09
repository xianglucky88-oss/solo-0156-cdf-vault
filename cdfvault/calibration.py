"""Calibration-archive view: exact per-symbol frequencies for each group.

This module is a stable, story-oriented facade over
:mod:`cdfvault.count_archive`.
"""

from .archive_counts import (
    CalibrationCountArchive,
    CountArchive,
    CountGroupSummary,
    DirichletCandidate,
    GroupCounts,
    ModelSelection,
    aggregate_group_counts,
    build_count_archive,
    decode_count_archive,
    inspect_count_archive,
    open_count_archive,
    read_group_counts,
    select_dirichlet_model,
    write_count_archive,
)

CalibrationArchive = CountArchive
CalibrationGroup = GroupCounts
CalibrationCandidate = DirichletCandidate
CalibrationSelection = ModelSelection


def review_group_counts(archive: CountArchive, group_id):
    """Return the exact quantized-symbol frequency vector for one group."""

    return read_group_counts(archive, group_id)


def review_all_groups(archive: CountArchive) -> tuple[GroupCounts, ...]:
    return decode_count_archive(archive)


def build_calibration_archive(worker_reports, candidates, *, alphabet_size=None):
    return build_count_archive(worker_reports, candidates, alphabet_size=alphabet_size)


__all__ = [
    'CalibrationArchive',
    'CalibrationCandidate',
    'CalibrationCountArchive',
    'CalibrationGroup',
    'CalibrationSelection',
    'CountArchive',
    'CountGroupSummary',
    'DirichletCandidate',
    'GroupCounts',
    'ModelSelection',
    'aggregate_group_counts',
    'build_calibration_archive',
    'build_count_archive',
    'decode_count_archive',
    'inspect_count_archive',
    'open_count_archive',
    'read_group_counts',
    'review_all_groups',
    'review_group_counts',
    'select_dirichlet_model',
    'write_count_archive',
]
