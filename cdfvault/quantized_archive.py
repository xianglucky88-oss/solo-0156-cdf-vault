"""Archive of integer codeword streams plus the reconstruction lookup.

Real-valued features are quantized *before* they reach this module: the
archive tool accepts only integer codewords, exactly like the base codec.  The
model block it stores also carries every interval's reconstruction value along
with this round's conditional tables, so a reader can select any single frame
from the archive alone and read back the reconstruction values written for it.
"""
from dataclasses import dataclass
from struct import Struct

from .context import context_digest, context_ids
from .decoder import decode_payload
from .directory import build_directory, read_directory
from .encoder import encode_payload
from .frame import Frame
from .frame_wire import pack_frame, unpack_frame
from .inspection import FrameSummary
from .limits import MAX_FRAMES, MAX_SYMBOLS
from .quantized_model import QuantizedModel, pack_quantized_model, quantized_model_digest, unpack_quantized_model

HEADER = Struct('>4sII')
_MAGIC = b'QVA1'


@dataclass(frozen=True, slots=True)
class QuantizedArchive:
    """An archive whose frames carry integer codewords, not real feature values."""

    quantized_model: QuantizedModel
    spans: tuple
    data: bytes

    @property
    def quantizer(self):
        return self.quantized_model.quantizer

    @property
    def model(self):
        return self.quantized_model.model

    def frame(self, index):
        if type(index) is not int or not 0 <= index < len(self.spans):
            raise IndexError('frame index outside archive')
        start, stop = self.spans[index]
        return unpack_frame(memoryview(self.data)[start:stop])

    def codewords(self, index, contexts):
        """Decode one selected frame to its integer codewords."""
        return _decode_frame(self.quantized_model, self.frame(index), contexts)

    def reconstruction(self, codewords):
        """Map codewords back to the reconstruction values written for them."""
        return self.quantizer.decode_stream(codewords)

    def read(self, index, contexts):
        """Read one frame and return the reconstruction values it stands for."""
        return self.reconstruction(self.codewords(index, contexts))


def _decode_frame(quantized_model, frame, contexts):
    contexts = context_ids(contexts, len(quantized_model.model.tables))
    if len(contexts) != frame.symbols or context_digest(contexts) != frame.context_id:
        raise ValueError('frame context stream differs from encoding')
    if quantized_model_digest(quantized_model) != frame.model_id:
        raise ValueError('frame model differs from encoding')
    codewords = decode_payload(quantized_model.model, frame.payload, frame.bits, contexts)
    if encode_payload(quantized_model.model, codewords, contexts) != (frame.payload, frame.bits):
        raise ValueError('noncanonical arithmetic payload')
    return codewords


def _encode_block(quantized_model, codewords, contexts):
    contexts = context_ids(contexts, len(quantized_model.model.tables))
    symbols = tuple(quantized_model.model.alphabet.validate(codeword) for codeword in codewords)
    if len(symbols) != len(contexts):
        raise ValueError('codeword/context length mismatch')
    payload, bits = encode_payload(quantized_model.model, symbols, contexts)
    return Frame(len(symbols), quantized_model_digest(quantized_model), context_digest(contexts),
                 bits, payload)


def _pair_blocks(codewords, contexts, block_size):
    if type(block_size) is not int or not 1 <= block_size <= MAX_SYMBOLS:
        raise ValueError('block size outside frame limit')
    symbols = tuple(codewords)
    contexts = tuple(contexts)
    if len(symbols) != len(contexts):
        raise ValueError('codeword/context length mismatch')
    for start in range(0, len(symbols), block_size):
        yield symbols[start:start + block_size], contexts[start:start + block_size]


def write_quantized_archive(quantized_model, features, contexts, *, block_size=1024):
    """Quantize features to codewords, then entropy-code them per context."""
    if not isinstance(quantized_model, QuantizedModel):
        raise ValueError('expected a QuantizedModel')
    features = tuple(features)
    contexts = tuple(contexts)
    if len(features) != len(contexts):
        raise ValueError('feature/context length mismatch')
    codewords = quantized_model.encode(features)
    frames = []
    for block_codewords, block_contexts in _pair_blocks(codewords, contexts, block_size):
        if len(frames) >= MAX_FRAMES:
            raise ValueError('too many frames')
        frames.append(pack_frame(_encode_block(quantized_model, block_codewords, block_contexts)))
    encoded_model = pack_quantized_model(quantized_model)
    directory = build_directory(tuple(map(len, frames)))
    return b''.join((HEADER.pack(_MAGIC, len(encoded_model), len(frames)),
                     encoded_model, directory, *frames))


def open_quantized_archive(data):
    """Parse the header, model block, and directory without reading frame bodies."""
    data = bytes(data)
    if len(data) < HEADER.size:
        raise ValueError('truncated archive header')
    magic, model_size, count = HEADER.unpack_from(data)
    stop = HEADER.size + model_size
    if magic != _MAGIC or stop > len(data):
        raise ValueError('invalid archive header')
    quantized_model = unpack_quantized_model(memoryview(data)[HEADER.size:stop])
    return QuantizedArchive(quantized_model, read_directory(memoryview(data), stop, count), data)


def decode_quantized_archive(archive, contexts):
    """Recover reconstruction values for every frame of an archive."""
    if not isinstance(archive, QuantizedArchive):
        raise ValueError('expected a QuantizedArchive')
    contexts = iter(contexts)
    codewords = []
    for index in range(len(archive.spans)):
        frame = archive.frame(index)
        codewords.extend(_decode_frame(archive.quantized_model, frame,
                                       _take(contexts, frame.symbols, index)))
    sentinel = object()
    if next(contexts, sentinel) is not sentinel:
        raise ValueError('extra archive contexts')
    return archive.reconstruction(tuple(codewords))


def _take(contexts, count, index):
    values = []
    for _ in range(count):
        try:
            values.append(next(contexts))
        except StopIteration:
            raise ValueError(f'frame {index} needs {count} contexts') from None
    return tuple(values)


def decode_quantized_frames(archive, start, stop, context_provider):
    """Decode selected frames and return their reconstruction values."""
    if not isinstance(archive, QuantizedArchive):
        raise ValueError('expected a QuantizedArchive')
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(archive.spans):
        raise ValueError('frame range outside archive')
    values = []
    for index in range(start, stop):
        frame = archive.frame(index)
        codewords = _decode_frame(archive.quantized_model, frame,
                                  context_provider(index, frame.symbols))
        values.append(archive.reconstruction(codewords))
    return tuple(values)


def inspect_quantized_archive(archive):
    """Report per-frame sizes and context identities without decoding values."""
    if not isinstance(archive, QuantizedArchive):
        raise ValueError('expected a QuantizedArchive')
    expected = quantized_model_digest(archive.quantized_model)
    summaries = []
    for index, (start, stop) in enumerate(archive.spans):
        frame = archive.frame(index)
        if frame.model_id != expected:
            raise ValueError(f'frame {index} uses another model')
        summaries.append(FrameSummary(index, frame.symbols, frame.bits, stop - start,
                                      frame.context_id.hex()))
    return tuple(summaries)
