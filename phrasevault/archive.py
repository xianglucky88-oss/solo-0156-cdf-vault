"""Phrase-segmentation archives: shared model plus one best cut per frame."""
from dataclasses import dataclass
from struct import Struct

from .bitpack import id_width, pack_ids, unpack_ids
from .limits import ARCHIVE_MAGIC, MAX_FRAMES
from .segment import best_segmentation
from .wire import (PhraseFrame, pack_phrase_frame, pack_phrase_model,
                   phrase_model_digest, unpack_phrase_frame, unpack_phrase_model)

_ARCHIVE_HEADER = Struct('>4sII')
_DIRECTORY_ENTRY = Struct('>QI')


def build_directory(sizes):
    directory = bytearray()
    offset = 0
    for size in sizes:
        directory.extend(_DIRECTORY_ENTRY.pack(offset, size))
        offset += size
    return bytes(directory)


def read_directory(data, start, count):
    stop = start + count * _DIRECTORY_ENTRY.size
    if count > MAX_FRAMES or len(data) < stop:
        raise ValueError('phrase archive directory outside input')
    expected_offset = 0
    spans = []
    for offset, length in _DIRECTORY_ENTRY.iter_unpack(data[start:stop]):
        if offset != expected_offset or length == 0:
            raise ValueError('noncontiguous phrase archive frames')
        frame_start = stop + offset
        frame_end = frame_start + length
        if frame_end > len(data):
            raise ValueError('phrase archive frame outside byte range')
        spans.append((frame_start, frame_end))
        expected_offset += length
    if stop + expected_offset != len(data):
        raise ValueError('phrase archive trailing data')
    return tuple(spans)


@dataclass(frozen=True, slots=True)
class PhraseArchive:
    model: object
    spans: tuple
    data: bytes

    def frame(self, index):
        if type(index) is not int or not 0 <= index < len(self.spans):
            raise IndexError('phrase frame index outside archive')
        start, end = self.spans[index]
        return unpack_phrase_frame(memoryview(self.data)[start:end])

    def __len__(self):
        return len(self.spans)


def encode_phrase_frame(frame, model):
    """Compute the Viterbi cut of ``frame`` and pack its phrase ids."""
    segmentation = best_segmentation(frame, model)
    width = id_width(model.vocabulary.phrase_count)
    payload, bits = pack_ids(segmentation.phrase_ids, width)
    frame_record = PhraseFrame(len(segmentation.frame), len(segmentation.phrase_ids),
                               bits, phrase_model_digest(model), payload)
    return frame_record, segmentation


def write_phrase_archive(frames, model):
    """Build a binary archive whose frames are the model's best legal cuts.

    The archive binds the caller-precision frequency table (integer
    frequencies summing to ``precision``); frames are Viterbi-cut under that
    same table so an opened archive is self-consistent.  The full-precision
    weights carried by a fitted :class:`PhraseModel` only drive estimation.
    """
    frames = tuple(frames)
    if len(frames) > MAX_FRAMES:
        raise ValueError('too many phrase frames')
    cut_model = model.precision_view() if model.precision is not None else model
    records = []
    for frame in frames:
        record, _segmentation = encode_phrase_frame(frame, cut_model)
        records.append(pack_phrase_frame(record))
    model_blob = pack_phrase_model(cut_model)
    directory = build_directory(tuple(map(len, records)))
    raw = b''.join((_ARCHIVE_HEADER.pack(ARCHIVE_MAGIC, len(model_blob), len(records)),
                    model_blob, directory, *records))
    return raw


def open_phrase_archive(data):
    data = bytes(data)
    if len(data) < _ARCHIVE_HEADER.size:
        raise ValueError('truncated phrase archive header')
    magic, model_size, count = _ARCHIVE_HEADER.unpack_from(data)
    model_stop = _ARCHIVE_HEADER.size + model_size
    if magic != ARCHIVE_MAGIC or model_size == 0 or model_stop > len(data):
        raise ValueError('invalid phrase archive header')
    model = unpack_phrase_model(memoryview(data)[_ARCHIVE_HEADER.size:model_stop])
    spans = read_directory(memoryview(data), model_stop, count)
    return PhraseArchive(model, spans, data)


def decode_phrase_frame(model, frame):
    """Decode one packed frame back to its original raw symbol tuple."""
    if frame.model_id != phrase_model_digest(model):
        raise ValueError('phrase frame model identity differs from archive model')
    width = id_width(model.vocabulary.phrase_count)
    phrase_ids = unpack_ids(frame.payload, width, frame.phrase_count)
    if frame.bits != width * frame.phrase_count:
        raise ValueError('phrase frame bit count does not match identifier width')
    symbols = []
    for phrase_id in phrase_ids:
        try:
            phrase = model.vocabulary.phrases[phrase_id]
        except IndexError:
            raise ValueError('phrase id outside vocabulary')
        symbols.extend(phrase)
    result = tuple(symbols)
    if len(result) != frame.symbol_count:
        raise ValueError('decoded phrase sequence does not cover declared symbol count')
    return result


def decode_phrase_archive(archive):
    """Decode every frame independently; returns the original symbol strings."""
    return tuple(decode_phrase_frame(archive.model, archive.frame(index))
                 for index in range(len(archive.spans)))


@dataclass(frozen=True, slots=True)
class PhraseFrameSummary:
    index: int
    symbols: int
    phrases: int
    bits: int
    wire_bytes: int
    model_id: str


def inspect_phrase_archive(archive):
    summaries = []
    expected_id = phrase_model_digest(archive.model)
    for index, (start, stop) in enumerate(archive.spans):
        frame = archive.frame(index)
        if frame.model_id != expected_id:
            raise ValueError(f'phrase frame {index} uses another model')
        summaries.append(PhraseFrameSummary(index, frame.symbol_count, frame.phrase_count,
                                            frame.bits, stop - start, frame.model_id.hex()))
    return tuple(summaries)
