from .context import context_digest, context_ids
from .decoder import decode_payload
from .encoder import encode_payload
from .model_identity import model_digest


def decode_frame(model, frame, contexts):
    contexts = context_ids(contexts, model.context_count)
    if len(contexts) != frame.symbols or context_digest(contexts) != frame.context_id:
        raise ValueError('frame context stream differs from encoding')
    if model_digest(model) != frame.model_id:
        raise ValueError('frame model differs from encoding')
    symbols = decode_payload(model, frame.payload, frame.bits, contexts)
    if encode_payload(model, symbols, contexts) != (frame.payload, frame.bits):
        raise ValueError('noncanonical arithmetic payload')
    return symbols
