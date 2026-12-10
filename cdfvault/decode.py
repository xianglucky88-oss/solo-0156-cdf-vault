from .context import primer_window
from .decoder import decode_payload
from .encoder import encode_payload
from .model_identity import model_digest


def decode_frame(model, frame):
    if model_digest(model) != frame.model_id:
        raise ValueError('frame model differs from encoding')
    window = primer_window(model.alphabet.size, model.order, frame.primer)
    symbols = decode_payload(model, frame.payload, frame.bits, frame.symbols, window)
    replay = primer_window(model.alphabet.size, model.order, frame.primer)
    if encode_payload(model, symbols, replay) != (frame.payload, frame.bits):
        raise ValueError('noncanonical arithmetic payload')
    return symbols
