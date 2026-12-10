"""Archive writer for the soft mixture codec (model travels with the frames)."""
from struct import Struct
from .blocks import pair_blocks
from .directory import build_directory
from .limits import MAX_FRAMES
from .soft_encode import encode_soft_frame
from .soft_frame_wire import pack_soft_frame
from .soft_model_wire import pack_soft_model
from .soft_weights import pack_weights

HEADER = Struct('>4sII')


def write_soft_archive(model, symbols, weights, *, block_size=1024):
    """Write a self-contained archive.

    ``weights`` is a per-symbol iterable of category probability vectors.
    The fitted model, a frame directory and every frame (including its own
    probability series) are concatenated into one byte string.
    """
    weight_vectors = tuple(weights)
    symbols = tuple(symbols)
    if len(weight_vectors) != len(symbols):
        raise ValueError('one probability vector is required per symbol')
    frames = []
    for block_symbols, block_weights in pair_blocks(symbols, weight_vectors, block_size):
        if len(frames) >= MAX_FRAMES:
            raise ValueError('too many frames')
        packed_weights = pack_weights(block_weights, model.categories)
        frames.append(pack_soft_frame(encode_soft_frame(model, block_symbols, packed_weights)))
    encoded_model = pack_soft_model(model)
    directory = build_directory(tuple(map(len, frames)))
    return b''.join((HEADER.pack(b'SCV1', len(encoded_model), len(frames)),
                     encoded_model, directory, *frames))
