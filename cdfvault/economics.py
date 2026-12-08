from dataclasses import dataclass
from .encode import encode_frame
from .entropy import expected_bits
from .frame_wire import pack_frame


@dataclass(frozen=True, slots=True)
class BitBudget:
    expected_bits: float
    payload_bits: int
    wire_bits: int
    fixed_width_bits: int


def bit_budget(model, symbols, contexts):
    symbols, contexts = tuple(symbols), tuple(contexts)
    frame = encode_frame(model, symbols, contexts)
    fixed_width = (model.alphabet.size - 1).bit_length()
    return BitBudget(expected_bits(model, symbols, contexts), frame.bits,
                     8 * len(pack_frame(frame)), fixed_width * len(symbols))
