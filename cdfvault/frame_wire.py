from struct import Struct
from zlib import crc32
from .frame import Frame

_HEADER = Struct('>4sII32s32s')
_CHECKSUM = Struct('>I')


def pack_frame(frame):
    body = _HEADER.pack(b'RNG1', frame.symbols, frame.bits, frame.model_id, frame.context_id) + frame.payload
    return body + _CHECKSUM.pack(crc32(body))


def unpack_frame(data):
    view = memoryview(data)
    if len(view) < _HEADER.size + _CHECKSUM.size:
        raise ValueError('truncated frame')
    magic, symbols, bits, model_id, context_id = _HEADER.unpack_from(view)
    if magic != b'RNG1' or len(view) != _HEADER.size + (bits + 7) // 8 + _CHECKSUM.size:
        raise ValueError('frame header or declared length mismatch')
    end = len(view) - _CHECKSUM.size
    if crc32(view[:end]) != _CHECKSUM.unpack_from(view, end)[0]:
        raise ValueError('frame checksum mismatch')
    return Frame(symbols, model_id, context_id, bits, bytes(view[_HEADER.size:end]))
