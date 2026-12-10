from .decode import decode_frame


def decode_archive(archive):
    output = []
    for index in range(len(archive.spans)):
        output.extend(decode_frame(archive.model, archive.frame(index)))
    return tuple(output)
