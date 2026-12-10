"""Actual bit accounting for soft frames and their carried weight series."""
from dataclasses import dataclass
from .soft_encode import encode_soft_frame
from .soft_entropy import soft_expected_bits
from .soft_frame_wire import pack_soft_frame


@dataclass(frozen=True, slots=True)
class SoftBitBudget:
    expected_bits: float
    payload_bits: int
    weight_bits: int
    wire_bits: int
    fixed_width_bits: int


def soft_bit_budget(model, symbols, weights):
    symbols, weight_list = tuple(symbols), tuple(weights)
    frame = encode_soft_frame(model, symbols, weight_list)
    fixed_width = (model.alphabet.size - 1).bit_length()
    return SoftBitBudget(
        soft_expected_bits(model, symbols, weight_list),
        frame.bits,
        8 * len(frame.weight_bytes),
        8 * len(pack_soft_frame(frame)),
        fixed_width * len(symbols))
