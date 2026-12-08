from .decode import decode_frame


def decode_frames(archive, start, stop, context_provider):
    if type(start) is not int or type(stop) is not int or not 0 <= start <= stop <= len(archive.spans):
        raise ValueError('frame range outside archive')
    values = []
    for index in range(start, stop):
        frame = archive.frame(index)
        contexts = context_provider(index, frame.symbols)
        values.append(decode_frame(archive.model, frame, contexts))
    return tuple(values)
