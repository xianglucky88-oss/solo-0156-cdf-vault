"""Public soft frame decoding entry point with strict rejection rules."""
from .soft_decoder import decode_soft_payload
from .soft_encoder import encode_soft_payload
from .soft_frame_wire import unpack_soft_frame
from .soft_model_meta import model_digest
from .soft_weights import canonical_weights, weight_stream_digest


def decode_soft_frame(model, frame, weights=None):
    """Losslessly recover a frame's symbols.

    The probability series is read from the frame itself.  When ``weights`` is
    supplied it must canonicalize to exactly the carried series, otherwise the
    frame is rejected.  A frame built under another model or carrying a
    modified series is rejected as well.
    """
    if model_digest(model) != frame.model_id:
        raise ValueError('frame model differs from encoding')
    packed = frame.weight_bytes
    if weight_stream_digest(packed, model.categories) != frame.weight_id:
        raise ValueError('frame probability series differs from encoding')
    if weights is not None:
        supplied = canonical_weights(weights, model.categories)
        if supplied != packed:
            raise ValueError('supplied probability series does not match the frame')
    symbols = decode_soft_payload(model, frame.payload, frame.bits, frame.symbols, packed)
    # Canonical re-encoding proves the payload uniquely matches the symbols
    # under exactly the carried probability series.
    if encode_soft_payload(model, symbols, packed) != (frame.payload, frame.bits):
        raise ValueError('noncanonical soft arithmetic payload')
    return symbols


def read_soft_frame(model, packed_frame, weights=None):
    """Unpack a wire frame (validating seals) and decode it."""
    frame = unpack_soft_frame(packed_frame, model.categories)
    return decode_soft_frame(model, frame, weights)
