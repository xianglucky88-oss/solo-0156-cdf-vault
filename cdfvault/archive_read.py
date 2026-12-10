from dataclasses import dataclass
from .archive_write import HEADER
from .directory import read_directory
from .frame_wire import unpack_frame
from .model import Model
from .model_wire import unpack_model


@dataclass(frozen=True, slots=True)
class Archive:
    model: Model
    spans: tuple
    data: bytes

    def frame(self, index):
        if type(index) is not int or not 0 <= index < len(self.spans):
            raise IndexError('frame index outside archive')
        start, end = self.spans[index]
        return unpack_frame(memoryview(self.data)[start:end])


def open_archive(data):
    data = bytes(data)
    if len(data) < HEADER.size:
        raise ValueError('truncated archive header')
    magic, model_size, count = HEADER.unpack_from(data)
    stop = HEADER.size + model_size
    if magic != b'CVL2' or stop > len(data):
        raise ValueError('invalid archive header')
    model = unpack_model(memoryview(data)[HEADER.size:stop])
    return Archive(model, read_directory(memoryview(data), stop, count), data)
