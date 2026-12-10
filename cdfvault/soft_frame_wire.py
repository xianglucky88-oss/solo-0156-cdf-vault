"""Wire protocol for soft frames, including rejection of bad probability series.

Layout::

    magic 'SFT1' | symbol count | valid bits
    model digest (32B) | weight digest (32B) | integrity digest (32B)
    weight byte length | weight series | arithmetic payload | CRC32

The integrity digest covers the model fingerprint, the canonical probability
series and the arithmetic payload.  A reader can only reconstruct a frame when
the carried series re-hashes to the stored weight digest, matches the model's
category count and the integrity digest still verifies.  Any altered,
truncated or mis-routed series is rejected before a symbol is decoded.
"""
from hashlib import sha256
from struct import Struct
from zlib import crc32
from .soft_frame import SoftFrame
from .soft_weights import weight_stream_digest

_HEADER = Struct('>4sII32s32s32sQ')
_CHECKSUM = Struct('>I')


def integrity_digest(model_id, weight_id, payload):
    digest = sha256()
    digest.update(b'SFT1')
    digest.update(model_id)
    digest.update(weight_id)
    digest.update(payload)
    return digest.digest()


def pack_soft_frame(frame):
    seal = integrity_digest(frame.model_id, frame.weight_id, frame.payload)
    body = (_HEADER.pack(b'SFT1', frame.symbols, frame.bits, frame.model_id,
                         frame.weight_id, seal, len(frame.weight_bytes))
            + frame.weight_bytes + frame.payload)
    return body + _CHECKSUM.pack(crc32(body))


def unpack_soft_frame(data, categories):
    view = memoryview(data)
    if len(view) < _HEADER.size + _CHECKSUM.size:
        raise ValueError('truncated soft frame')
    (magic, symbols, bits, model_id, weight_id, seal,
     weight_len) = _HEADER.unpack_from(view)
    payload_start = _HEADER.size + weight_len
    end = len(view) - _CHECKSUM.size
    if magic != b'SFT1' or payload_start > end:
        raise ValueError('soft frame header or declared length mismatch')
    if len(view) != payload_start + (bits + 7) // 8 + _CHECKSUM.size:
        raise ValueError('soft frame payload length mismatch')
    if crc32(view[:end]) != _CHECKSUM.unpack_from(view, end)[0]:
        raise ValueError('soft frame checksum mismatch')
    weight_bytes = bytes(view[_HEADER.size:payload_start])
    if weight_stream_digest(weight_bytes, categories) != weight_id:
        raise ValueError('carried probability series is wrong or tampered')
    payload = bytes(view[payload_start:end])
    if integrity_digest(model_id, weight_id, payload) != seal:
        raise ValueError('soft frame integrity seal mismatch')
    return SoftFrame(symbols, model_id, weight_id, weight_bytes, bits, payload)
