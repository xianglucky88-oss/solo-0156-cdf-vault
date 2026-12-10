"""Public soft frame encoding entry point."""
from .soft_encoder import encode_soft_payload
from .soft_frame import SoftFrame
from .soft_model_meta import model_digest
from .soft_weights import canonical_weights, weight_stream_digest
from .symbols import frame_symbols


def encode_soft_frame(model, symbols, weights):
    """Encode one frame.

    ``weights`` is an iterable of category probability vectors (one per
    symbol) or pre-packed canonical bytes produced by
    :func:`~cdfvault.soft_weights.pack_weights`.  No vector is registered
    anywhere: the canonicalized series is embedded in the frame.
    """
    packed = canonical_weights(weights, model.categories)
    count = len(packed) // (2 * model.categories)
    symbols = frame_symbols(model.alphabet, symbols, count)
    if len(symbols) != count:
        raise ValueError('symbol count does not match the probability series')
    payload, bits = encode_soft_payload(model, symbols, packed)
    return SoftFrame(len(symbols), model_digest(model),
                     weight_stream_digest(packed, model.categories),
                     packed, bits, payload)
