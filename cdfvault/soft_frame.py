"""A soft frame: symbols, range-coded payload and the carried probability series.

The frame is self-describing: alongside the arithmetic payload it carries the
canonical fixed-point probability series used at every position.  The reader
therefore needs no registered probability vectors.  Tamper detection (digest
over model identity, weight series and payload) is enforced by the wire layer
in :mod:`cdfvault.soft_frame_wire`.
"""
from dataclasses import dataclass
from .bit_reader import validate_bits
from .limits import MAX_SYMBOLS

_MAX_WEIGHT_BYTES = 1 << 26  # 64 MiB cap for a single carried series


@dataclass(frozen=True, slots=True)
class SoftFrame:
    symbols: int
    model_id: bytes
    weight_id: bytes
    weight_bytes: bytes
    bits: int
    payload: bytes

    def __post_init__(self):
        if (type(self.symbols) is not int or not 0 <= self.symbols <= MAX_SYMBOLS
                or not isinstance(self.model_id, bytes) or len(self.model_id) != 32
                or not isinstance(self.weight_id, bytes) or len(self.weight_id) != 32
                or not isinstance(self.weight_bytes, bytes)
                or len(self.weight_bytes) > _MAX_WEIGHT_BYTES
                or not isinstance(self.payload, bytes)):
            raise ValueError('invalid soft frame shape')
        validate_bits(self.payload, self.bits)
        if self.bits > 32 * self.symbols + 2:
            raise ValueError('frame uses more bits than the codec bound')
