from .decode import decode_frame


def decode_frames(archive, start, stop):
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(archive.spans):
        raise ValueError('frame range outside archive')
    return tuple(decode_frame(archive.model, archive.frame(index)) for index in range(start, stop))
