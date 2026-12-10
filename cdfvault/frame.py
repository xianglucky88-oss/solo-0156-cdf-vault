from dataclasses import dataclass
from .bit_reader import validate_bits
from .limits import MAX_CONTEXTS, MAX_SYMBOLS


@dataclass(frozen=True, slots=True)
class Frame:
    symbols: int
    model_id: bytes
    primer: int
    bits: int
    payload: bytes

    def __post_init__(self):
        if (type(self.symbols) is not int or not 0 <= self.symbols <= MAX_SYMBOLS
                or not isinstance(self.model_id, bytes) or len(self.model_id) != 32
                or type(self.primer) is not int or not 0 <= self.primer < MAX_CONTEXTS
                or not isinstance(self.payload, bytes)):
            raise ValueError('invalid frame shape')
        validate_bits(self.payload, self.bits)
        if self.bits > 32 * self.symbols + 2:
            raise ValueError('frame uses more bits than the codec bound')
