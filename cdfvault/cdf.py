from bisect import bisect_right
from dataclasses import dataclass, field
from itertools import accumulate
from .limits import MAX_TOTAL


@dataclass(frozen=True, slots=True)
class CDF:
    frequencies: tuple[int, ...]
    boundaries: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        frequencies = tuple(self.frequencies)
        if not frequencies or any(type(x) is not int or x <= 0 for x in frequencies) or sum(frequencies) > MAX_TOTAL:
            raise ValueError('invalid frequencies')
        object.__setattr__(self, 'frequencies', frequencies)
        object.__setattr__(self, 'boundaries', tuple(accumulate(frequencies, initial=0)))

    @property
    def total(self):
        return self.boundaries[-1]

    def bounds(self, symbol):
        return self.boundaries[symbol], self.boundaries[symbol + 1]

    def find(self, target):
        if not 0 <= target < self.total:
            raise ValueError('target outside frequency table')
        return bisect_right(self.boundaries, target) - 1
