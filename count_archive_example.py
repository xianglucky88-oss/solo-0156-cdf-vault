"""End-to-end example for distributed Dirichlet–multinomial count archives.

Run from the repository root::

    python3 -B count_archive_example.py

The scenario has three worker endpoints.  Raw symbols remain at those
endpoints; the archive receives exact quantized-symbol count shards, merges
them by group, selects a Dirichlet–multinomial candidate in caller order, and
stores arithmetic-coded whole count combinations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cdfvault import (
    DirichletCandidate,
    WorkerReport,
    aggregate_group_counts,
    build_count_archive_result,
    open_count_archive,
    read_group_counts,
    select_dirichlet_model,
    expected_count_bits,
)


def main() -> dict:
    alphabet_size = 4

    # Each endpoint contributes only count vectors.  The first endpoint uses a
    # mapping from endpoint id to its group records; the others use record and
    # WorkerReport shapes to show the accepted input forms.
    worker_reports = [
        {
            'endpoint-1': [
                ('calib-a', (12, 3, 0, 7)),
                ('calib-b', (2, 2, 2, 2)),
            ]
        },
        [
            WorkerReport('endpoint-2', [
                ('calib-a', (1, 2, 3, 4)),
                ('calib-c', (5, 0, 5, 0)),
            ])
        ],
        [
            ('calib-a', {
                'counts': (0, 1, 1, 0),
                'worker_id': 'endpoint-3',
            })
        ],
    ]

    groups = aggregate_group_counts(worker_reports, alphabet_size)
    count_map = {group.group_id: group.counts for group in groups}
    assert count_map['calib-a'] == (13, 6, 4, 11)
    assert count_map['calib-b'] == (2, 2, 2, 2)
    assert count_map['calib-c'] == (5, 0, 5, 0)

    # Candidate order is authoritative for ties.  The duplicate leading
    # candidate below demonstrates that the first specification is retained.
    candidates = [
        DirichletCandidate((1.0, 1.0, 1.0, 1.0), name='uniform'),
        DirichletCandidate((2, 1, 1, 1), name='symbol-zero-heavy'),
        DirichletCandidate((1, 2, 1, 1), name='symbol-one-heavy'),
        DirichletCandidate((1.0, 1.0, 1.0, 1.0), name='uniform-duplicate'),
    ]
    selection = select_dirichlet_model(candidates, groups)

    # A separate exact tie check for a symmetric two-symbol batch.
    tie = select_dirichlet_model([(1, 2), (2, 1)], [(4, 4), (2, 2)])
    assert tie.index == 0

    raw, full_selection, merged_groups = build_count_archive_result(
        worker_reports,
        candidates,
        alphabet_size=alphabet_size,
    )
    assert full_selection.index == selection.index

    archive = open_count_archive(raw)
    assert archive.selected_index == selection.index
    assert len(archive) == len(groups)

    read_back = {}
    payload_bits = 0
    model_bits = 0.0
    summaries = archive.summaries()
    for index, group in enumerate(groups):
        exact = read_group_counts(archive, group.group_id)
        assert exact == group.counts
        read_back[group.group_id] = list(exact)
        summary = summaries[index]
        payload_bits += summary.payload_bits
        model_bits += expected_count_bits(group.counts, selection.alpha)

    fixed_width_count_bits = 32 * alphabet_size * len(groups)
    result = {
        'groups': {group.group_id: list(group.counts) for group in groups},
        'candidate_order': [candidate.name or list(candidate.alpha) for candidate in candidates],
        'candidate_scores': [round(score, 9) for score in selection.scores],
        'selected_index': selection.index,
        'selected_name': selection.candidate.name,
        'selected_alpha': list(selection.alpha),
        'tie_order_check_index': tie.index,
        'archive_bytes': len(raw),
        'payload_bits': payload_bits,
        'model_probability_bits': round(model_bits, 3),
        'fixed_width_uint32_count_bits': fixed_width_count_bits,
        'individual_reads': read_back,
        'summaries': [
            {
                'index': summary.index,
                'group_id': summary.group_id,
                'total': summary.total,
                'payload_bits': summary.payload_bits,
                'payload_bytes': summary.payload_bytes,
            }
            for summary in archive.summaries()
        ],
    }
    return result


if __name__ == '__main__':
    print(json.dumps(main(), ensure_ascii=False, indent=2))
