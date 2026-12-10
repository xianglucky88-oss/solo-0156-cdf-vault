"""随附模型的多帧归档写入、懒加载读取与整档解码。"""
from collections.abc import Sequence

from .codebook import Model
from .codec import decode_frame, encode_frame
from .wire import ArchiveEntry, WireError, pack_archive, unpack_archive, unpack_frame


class Frame:
    """归档中的一帧：目录身份、符号数与已校验的位流负载。"""

    __slots__ = ('name', 'symbol_count', 'payload', 'valid_bits')

    def __init__(self, name: str, symbol_count: int,
                 payload: bytes, valid_bits: int) -> None:
        self.name = name
        self.symbol_count = symbol_count
        self.payload = bytes(payload)
        self.valid_bits = valid_bits

    def __repr__(self) -> str:
        return (f'Frame(name={self.name!r}, symbols={self.symbol_count}, '
                f'valid_bits={self.valid_bits})')

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Frame):
            return NotImplemented
        return (self.name == other.name and self.symbol_count == other.symbol_count
                and self.payload == other.payload
                and self.valid_bits == other.valid_bits)


class Archive:
    """归档内存视图：模型与目录立即可用，帧体按编号懒加载并逐帧校验。"""

    def __init__(self, blob: bytes) -> None:
        self._blob = bytes(blob)
        self.model, self._entries = unpack_archive(self._blob)

    @property
    def entries(self) -> tuple[ArchiveEntry, ...]:
        return tuple(self._entries)

    def frame_count(self) -> int:
        return len(self._entries)

    def frame(self, index: int) -> Frame:
        if not 0 <= index < len(self._entries):
            raise ValueError(f'帧编号 {index} 超出范围 [0, {len(self._entries)})')
        entry = self._entries[index]
        segment = self._blob[entry.offset:entry.offset + entry.length]
        symbol_count, payload, valid_bits = unpack_frame(segment)
        return Frame(entry.name, symbol_count, payload, valid_bits)

    def frame_by_name(self, name: str) -> Frame:
        for index, entry in enumerate(self._entries):
            if entry.name == name:
                return self.frame(index)
        raise ValueError(f'归档中没有名为 {name!r} 的帧')


def open_archive(blob: bytes) -> Archive:
    """读取归档：校验整体校验和、模型与目录，但不解码任何帧体。"""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise WireError('归档必须是字节串')
    return Archive(bytes(blob))


def write_archive(model: Model,
                  frames: Sequence[tuple[str, Sequence[int], Sequence[Sequence[int]]]]
                  ) -> bytes:
    """逐帧编码并打包多帧归档。

    每帧三元组为 ``(帧名, 符号序列, 逐位置候选清单)``；帧名仅需在归档内唯一。
    """
    packed_frames: list[tuple[str, int, bytes, int]] = []
    seen: set[str] = set()
    for name, symbols, lists in frames:
        if not isinstance(name, str) or not name:
            raise ValueError('帧名必须是非空字符串')
        if name in seen:
            raise ValueError(f'帧名重复: {name}')
        seen.add(name)
        payload, valid_bits = encode_frame(model, symbols, lists)
        packed_frames.append((name, len(tuple(symbols)), payload, valid_bits))
    return pack_archive(model, packed_frames)


def decode_archive(archive: Archive,
                   frame_lists: Sequence[Sequence[Sequence[int]]]
                   ) -> tuple[tuple[int, ...], ...]:
    """按读者提供的每帧逐位置清单无损还原全部帧。"""
    if len(frame_lists) != archive.frame_count():
        raise ValueError(
            f'提供了 {len(frame_lists)} 份帧清单，归档实际有 {archive.frame_count()} 帧')
    decoded: list[tuple[int, ...]] = []
    for index, lists in enumerate(frame_lists):
        frame = archive.frame(index)
        symbols = decode_frame(archive.model, frame.payload,
                               frame.valid_bits, lists)
        if len(symbols) != frame.symbol_count:
            raise ValueError(f'帧 {index} 还原符号数与帧头声明不符')
        decoded.append(symbols)
    return tuple(decoded)


def model_from_archive(blob: bytes) -> Model:
    """不解码帧目录以外内容时直接取模型的便捷入口。"""
    return open_archive(blob).model


__all__ = ['Archive', 'Frame', 'decode_archive', 'model_from_archive',
           'open_archive', 'write_archive']
