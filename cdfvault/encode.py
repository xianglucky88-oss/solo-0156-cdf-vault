from .context import history_window
from .encoder import encode_payload
from .frame import Frame
from .model_identity import model_digest
from .symbols import symbol_tuple


def encode_frame(model, symbols, history=()):
    window = history_window(model.alphabet, model.order, history)
    symbols = symbol_tuple(model.alphabet, symbols)
    primer = window.id
    payload, bits = encode_payload(model, symbols, window)
    return Frame(len(symbols), model_digest(model), primer, bits, payload)
