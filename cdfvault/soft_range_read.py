"""Decode whole soft archives and selected frame ranges."""
from .soft_decode import decode_soft_frame


def decode_soft_archive(archive):
    """Decode every frame; each frame supplies its own probability series."""
    output = []
    for index in range(len(archive.spans)):
        frame = archive.frame(index)
        output.extend(decode_soft_frame(archive.model, frame))
    return tuple(output)


def decode_soft_frames(archive, start, stop):
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(archive.spans):
        raise ValueError('frame range outside archive')
    return tuple(decode_soft_frame(archive.model, archive.frame(index))
                 for index in range(start, stop))
