from .context import context_digest, context_ids
from .encoder import encode_payload
from .frame import Frame
from .model_identity import model_digest
from .symbols import frame_symbols


def encode_frame(model, symbols, contexts):
    contexts = context_ids(contexts, model.context_count)
    symbols = frame_symbols(model.alphabet, symbols, len(contexts))
    payload, bits = encode_payload(model, symbols, contexts)
    return Frame(len(symbols), model_digest(model), context_digest(contexts), bits, payload)
