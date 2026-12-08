from dataclasses import dataclass
from .limits import MAX_TOTAL


@dataclass(frozen=True, slots=True)
class Alphabet:
    size: int

    def __post_init__(self):
        if type(self.size) is not int or not 1 <= self.size <= MAX_TOTAL:
            raise ValueError('alphabet size out of range')

    def validate(self, symbol):
        if type(symbol) is not int or not 0 <= symbol < self.size:
            raise ValueError('symbol outside alphabet')
        return symbol
