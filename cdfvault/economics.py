from dataclasses import dataclass
from .encode import encode_frame
from .entropy import expected_bits
from .frame_wire import pack_frame
from .symbols import symbol_tuple


@dataclass(frozen=True, slots=True)
class BitBudget:
    expected_bits: float
    payload_bits: int
    wire_bits: int
    fixed_width_bits: int


def bit_budget(model, symbols, history=()):
    symbols = symbol_tuple(model.alphabet, symbols)
    frame = encode_frame(model, symbols, history)
    fixed_width = (model.alphabet.size - 1).bit_length()
    return BitBudget(expected_bits(model, symbols, history), frame.bits,
                     8 * len(pack_frame(frame)), fixed_width * len(symbols))
