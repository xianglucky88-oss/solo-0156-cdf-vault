from .limits import STATE_BITS

TOP = (1 << STATE_BITS) - 1
HALF = (TOP + 1) // 2
QUARTER = HALF // 2


def narrow(low, high, lower, upper, total):
    width = high - low + 1
    return low + width * lower // total, low + width * upper // total - 1


def target(low, high, code, total):
    return ((code - low + 1) * total - 1) // (high - low + 1)


def region(low, high):
    if high < HALF:
        return 0
    if low >= HALF:
        return HALF
    if low >= QUARTER and high < HALF + QUARTER:
        return QUARTER
    return None


def expand(low, high, offset):
    return (low - offset) << 1, ((high - offset) << 1) | 1
