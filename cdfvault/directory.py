from struct import Struct
from .limits import MAX_FRAMES

_ENTRY = Struct('>QI')


def build_directory(sizes):
    directory = bytearray()
    offset = 0
    for size in sizes:
        directory.extend(_ENTRY.pack(offset, size))
        offset += size
    return bytes(directory)


def read_directory(data, start, count):
    stop = start + count * _ENTRY.size
    if count > MAX_FRAMES or len(data) < stop:
        raise ValueError('archive directory outside input')
    expected = 0
    spans = []
    for offset, length in _ENTRY.iter_unpack(data[start:stop]):
        if offset != expected or not length or stop + offset + length > len(data):
            raise ValueError('noncontiguous or truncated archive frames')
        spans.append((stop + offset, stop + offset + length))
        expected += length
    if stop + expected != len(data):
        raise ValueError('archive trailing data')
    return tuple(spans)
