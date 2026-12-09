"""Strict binary serialization for phrase models and segmented frames.

Layouts (big-endian, stdlib ``struct`` only)::

    model blob  PMV1 | V:u32 | K:u32 | P:u32(0 for raw weights) | alpha:f64
                | for each phrase: L:u32 | L * symbol:u32
                | K * frequency (u32 when P>0, else f64)

    frame record PFR1 | N:u32(symbol count) | M:u32(phrase count)
                | bits:u32 | model_id:32B | payload | crc32:u32
"""
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct
from zlib import crc32

from .bitpack import validate_payload
from .limits import FRAME_MAGIC, MODEL_MAGIC, MAX_FRAMES, MAX_PHRASES
from .model import PhraseModel
from .vocabulary import PhraseVocabulary

_MODEL_HEADER = Struct('>4sIIId')
_U32 = Struct('>I')
_F64 = Struct('>d')
_FRAME_HEADER = Struct('>4sIII32s')
_CRC = Struct('>I')

MODEL_ID_BYTES = 32


def pack_phrase_model(model):
    vocabulary = model.vocabulary
    phrases = vocabulary.phrases
    k = vocabulary.phrase_count
    precision = model.precision if model.precision is not None else 0
    out = bytearray(_MODEL_HEADER.pack(MODEL_MAGIC, vocabulary.alphabet_size, k,
                                       precision, float(model.pseudocount)))
    for phrase in phrases:
        out.extend(_U32.pack(len(phrase)))
        for symbol in phrase:
            out.extend(_U32.pack(symbol))
    if precision:
        for frequency in model.frequencies:
            out.extend(_U32.pack(frequency))
    else:
        for weight in model.frequencies:
            out.extend(_F64.pack(float(weight)))
    return bytes(out)


def unpack_phrase_model(data):
    data = bytes(data)
    if len(data) < _MODEL_HEADER.size:
        raise ValueError('truncated phrase model header')
    magic, alphabet_size, k, precision, pseudocount = _MODEL_HEADER.unpack_from(data)
    if magic != MODEL_MAGIC or not 1 <= k <= MAX_PHRASES:
        raise ValueError('unsupported phrase model header')
    if precision and (precision < k or precision > (1 << 24)):
        raise ValueError('phrase model precision out of range')
    offset = _MODEL_HEADER.size
    phrases = []
    for _ in range(k):
        if offset + _U32.size > len(data):
            raise ValueError('truncated phrase length')
        length = _U32.unpack_from(data, offset)[0]
        offset += _U32.size
        if length == 0 or offset + length * _U32.size > len(data):
            raise ValueError('truncated phrase symbols')
        phrase = tuple(_U32.unpack_from(data, offset + i * _U32.size)[0] for i in range(length))
        offset += length * _U32.size
        phrases.append(phrase)
    vocabulary = PhraseVocabulary(phrases, alphabet_size)
    if precision:
        if offset + k * _U32.size != len(data):
            raise ValueError('phrase model frequency length mismatch')
        frequencies = tuple(_U32.unpack_from(data, offset + i * _U32.size)[0] for i in range(k))
        if sum(frequencies) != precision or any(f <= 0 for f in frequencies):
            raise ValueError('phrase model frequencies invalid')
        model = PhraseModel(vocabulary, frequencies, precision, pseudocount)
    else:
        if offset + k * _F64.size != len(data):
            raise ValueError('phrase model weight length mismatch')
        weights = tuple(_F64.unpack_from(data, offset + i * _F64.size)[0] for i in range(k))
        if any(w <= 0 or w != w for w in weights):
            raise ValueError('phrase model weights invalid')
        model = PhraseModel(vocabulary, weights, None, pseudocount)
    return model


def phrase_model_digest(model):
    return sha256(pack_phrase_model(model)).digest()


@dataclass(frozen=True, slots=True)
class PhraseFrame:
    symbol_count: int
    phrase_count: int
    bits: int
    model_id: bytes
    payload: bytes

    def __post_init__(self):
        if (type(self.symbol_count) is not int or self.symbol_count < 0
                or type(self.phrase_count) is not int or self.phrase_count < 0
                or type(self.bits) is not int or self.bits < 0
                or not isinstance(self.model_id, bytes) or len(self.model_id) != MODEL_ID_BYTES
                or not isinstance(self.payload, bytes)):
            raise ValueError('invalid phrase frame shape')
        validate_payload(self.payload, self.bits)
        if len(self.payload) != (self.bits + 7) // 8:
            raise ValueError('phrase frame payload length mismatch')


def pack_phrase_frame(frame):
    body = _FRAME_HEADER.pack(FRAME_MAGIC, frame.symbol_count, frame.phrase_count,
                              frame.bits, frame.model_id) + frame.payload
    return body + _CRC.pack(crc32(body))


def unpack_phrase_frame(data):
    view = memoryview(data)
    if len(view) < _FRAME_HEADER.size + _CRC.size:
        raise ValueError('truncated phrase frame')
    magic, symbol_count, phrase_count, bits, model_id = _FRAME_HEADER.unpack_from(view)
    if magic != FRAME_MAGIC:
        raise ValueError('unsupported phrase frame magic')
    expected_length = _FRAME_HEADER.size + (bits + 7) // 8 + _CRC.size
    if len(view) != expected_length:
        raise ValueError('phrase frame declared length mismatch')
    end = len(view) - _CRC.size
    if crc32(view[:end]) != _CRC.unpack_from(view, end)[0]:
        raise ValueError('phrase frame checksum mismatch')
    payload = bytes(view[_FRAME_HEADER.size:end])
    frame = PhraseFrame(symbol_count, phrase_count, bits, model_id, payload)
    if frame.phrase_count == 0 and (frame.bits != 0 or payload):
        raise ValueError('empty phrase frame must carry no payload')
    return frame
