from struct import Struct
from .blocks import pair_blocks
from .directory import build_directory
from .encode import encode_frame
from .frame_wire import pack_frame
from .limits import MAX_FRAMES
from .model_wire import pack_model

HEADER = Struct('>4sII')


def write_archive(model, symbols, contexts, *, block_size=1024):
    frames = []
    for block_symbols, block_contexts in pair_blocks(symbols, contexts, block_size):
        if len(frames) >= MAX_FRAMES:
            raise ValueError('too many frames')
        frames.append(pack_frame(encode_frame(model, block_symbols, block_contexts)))
    encoded_model = pack_model(model)
    directory = build_directory(tuple(map(len, frames)))
    return b''.join((HEADER.pack(b'CVL1', len(encoded_model), len(frames)), encoded_model, directory, *frames))
