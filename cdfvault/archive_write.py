from collections import deque
from struct import Struct
from .blocks import blocks
from .directory import build_directory
from .encode import encode_frame
from .frame_wire import pack_frame
from .limits import MAX_FRAMES
from .model_wire import pack_model

HEADER = Struct('>4sII')


def write_archive(model, symbols, *, block_size=1024):
    # Framing never resets the context: each frame is primed with the most
    # recent history of the whole stream, so any frame decodes on its own.
    recent = deque(maxlen=model.order)
    frames = []
    for block in blocks(symbols, block_size):
        if len(frames) >= MAX_FRAMES:
            raise ValueError('too many frames')
        frames.append(pack_frame(encode_frame(model, block, tuple(recent))))
        recent.extend(block)
    encoded_model = pack_model(model)
    directory = build_directory(tuple(map(len, frames)))
    return b''.join((HEADER.pack(b'CVL2', len(encoded_model), len(frames)), encoded_model, directory, *frames))
