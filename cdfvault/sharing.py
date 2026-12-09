"""Cluster conte        return (tuple(_frequency_table(counts[0], precision),)ts onto a bounded set of shared frequency tables.

The objective is the whole-batch code length estimated from the integer
frequencies that will actually be stored.  Training counts do not depend on how
the batch is sliced into frames, and every tie is broken by context index, so a
reshuffled batch selects the same tables and the same context membership.
"""
from math import fsum, log2
from .limits import MAX_TOTAL
from .quantization import quantize


def _frequency_table(counts, precision):
    if not sum(counts):
        return (1,) * len(counts)
    return quantize(counts, precision)


def _estimated_bits(counts, frequencies, precision):
    """Code length of ``counts`` under the integer table ``frequencies``."""
    return fsum(count * log2(precision / frequency)
                for count, frequency in zip(counts, frequencies, strict=True) if count)


def cluster_bits(counts, precision):
    return _estimated_bits(counts, _frequency_table(counts, precision), precision)


def _sub(left, right):
    return tuple(x - y for x, y in zip(left, right, strict=True))


def _add(left, right):
    return tuple(x + y for x, y in zip(left, right, strict=True))


def shared_tables(counts, precision, table_limit):
    """Return ``(tables, assignment)`` using at most ``table_limit`` tables.

    Contexts start as singleton clusters.  Repeatedly the pair whose merge adds
    the fewest estimated bits is joined; ties resolve on the clusters' smallest
    context indices.  Then, while any strictly helps, one context is relocated
    or two contexts are exchanged.  All choices depend only on counts and
    context indices.
    """
    counts = [tuple(row) for row in counts]
    context_count = len(counts)
    if type(table_limit) is not int or table_limit < 1:
        raise ValueError('table limit must be positive')
    if not counts or type(precision) is not int or not 1 <= precision <= MAX_TOTAL:
        raise ValueError('clustering needs a valid precision and at least one context')
    if table_limit >= context_count:
        return tuple(_frequency_table(row, precision) for row in counts), tuple(range(context_count))
    if not any(map(sum, counts)):
        shape = len(counts[0])
        return ((_frequency_table(counts[0], precision),)
                + tuple((1,) * shape for _ in range(table_limit - 1)),
                tuple(range(table_limit - 1)) + (table_limit - 1,) * (context_count - table_limit + 1))

    merged = {rank: counts[rank] for rank in range(context_count)}
    value = {rank: cluster_bits(counts[rank], precision) for rank in range(context_count)}
    members = {rank: [rank] for rank in range(context_count)}
    alive = list(range(context_count))

    while len(alive) > table_limit:
        best = None
        for position, left in enumerate(alive):
            for right in alive[position + 1:]:
                cost = cluster_bits(_add(merged[left], merged[right]), precision)
                cost -= value[left] + value[right]
                rank = (cost, left, right)
                if best is None or rank < best[0]:
                    best = (rank, left, right)
        _, left, right = best
        merged[left] = _add(merged[left], merged[right])
        value[left] = cluster_bits(merged[left], precision)
        members[left].extend(members[right])
        alive.remove(right)
        for store in (merged, value, members):
            del store[right]

    # Deterministic refinement: relocate a context whenever it strictly helps.
    while True:
        change = None
        for context in range(context_count):
            home = next(group for group in alive if context in members[group])
            best_gain, best_group = 0, None
            for group in alive:
                if group == home:
                    continue
                new_group = cluster_bits(_add(merged[group], counts[context]), precision)
                new_home = cluster_bits(_sub(merged[home], counts[context]), precision)
                gain = value[group] + value[home] - new_group - new_home
                if gain > best_gain + 1e-9:
                    best_gain, best_group = gain, group
            if best_group is None:
                continue
            change = context
            destination = best_group
            members[home].remove(context)
            members[destination].append(context)
            merged[destination] = _add(merged[destination], counts[context])
            value[destination] = cluster_bits(merged[destination], precision)
            merged[home] = _sub(merged[home], counts[context])
            value[home] = cluster_bits(merged[home], precision)
            if not members[home]:
                alive.remove(home)
                for store in (merged, value, members):
                    del store[home]
            break
        if change is None:
            break

    # Deterministic pairwise swap refinement.
    changed = True
    while changed:
        changed = False
        for first in range(context_count):
            home = next(group for group in alive if first in members[group])
            for second in range(context_count):
                other = next(group for group in alive if second in members[group])
                if home == other or first == second:
                    continue
                a = _sub(_add(merged[home], counts[second]), counts[first])
                b = _sub(_add(merged[other], counts[first]), counts[second])
                gain = (value[home] + value[other]
                        - cluster_bits(a, precision) - cluster_bits(b, precision))
                if gain > 1e-9:
                    members[home].remove(first)
                    members[home].append(second)
                    members[other].remove(second)
                    members[other].append(first)
                    merged[home] = a
                    merged[other] = b
                    value[home] = cluster_bits(a, precision)
                    value[other] = cluster_bits(b, precision)
                    changed = True
                    break
            if changed:
                break

    ordered = sorted(alive)
    assignment = [0] * context_count
    tables = []
    for cluster, group in enumerate(ordered):
        for context in members[group]:
            assignment[context] = cluster
        tables.append(_frequency_table(merged[group], precision))
    return tuple(tables), tuple(assignment)
