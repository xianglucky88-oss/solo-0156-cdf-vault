"""Lazy archive reader; frame payloads stay untouched until a frame is opened."""
from dataclasses import dataclass
from .directory import read_directory
from .soft_archive_write import HEADER
from .soft_frame_wire import unpack_soft_frame
from .soft_model_wire import unpack_soft_model


@dataclass(frozen=True, slots=True)
class SoftArchive:
    model: object
    spans: tuple
    data: bytes

    def frame(self, index):
        if type(index) is not int or not 0 <= index < len(self.spans):
            raise IndexError('frame index outside archive')
        start, end = self.spans[index]
        return unpack_soft_frame(memoryview(self.data)[start:end], self.model.categories)


def open_soft_archive(data):
    data = bytes(data)
    if len(data) < HEADER.size:
        raise ValueError('truncated archive header')
    magic, model_size, count = HEADER.unpack_from(data)
    stop = HEADER.size + model_size
    if magic != b'SCV1' or stop > len(data):
        raise ValueError('invalid soft archive header')
    model = unpack_soft_model(memoryview(data)[HEADER.size:stop])
    return SoftArchive(model, read_directory(memoryview(data), stop, count), data)
