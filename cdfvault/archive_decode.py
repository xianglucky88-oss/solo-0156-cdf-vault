from itertools import islice
from .decode import decode_frame


def decode_archive(archive, contexts):
    contexts = iter(contexts)
    output = []
    for index in range(len(archive.spans)):
        frame = archive.frame(index)
        output.extend(decode_frame(archive.model, frame, islice(contexts, frame.symbols)))
    sentinel = object()
    if next(contexts, sentinel) is not sentinel:
        raise ValueError('extra archive contexts')
    return tuple(output)
