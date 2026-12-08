from .limits import MAX_TOTAL


def quantize(counts, total):
    counts = tuple(counts)
    if type(total) is not int or not counts or not len(counts) <= total <= MAX_TOTAL:
        raise ValueError('precision cannot represent every symbol')
    if any(type(x) is not int or x < 0 for x in counts):
        raise ValueError('counts must be nonnegative integers')
    if not sum(counts):
        counts = (1,) * len(counts)
    denominator = sum(counts)
    shares = [divmod(count * (total - len(counts)), denominator) for count in counts]
    frequencies = [1 + quotient for quotient, _ in shares]
    for i in sorted(range(len(counts)), key=lambda i: (-shares[i][1], i))[:total - sum(frequencies)]:
        frequencies[i] += 1
    return tuple(frequencies)
