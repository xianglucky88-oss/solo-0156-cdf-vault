"""归档与模型的只读检查视图。"""
from dataclasses import dataclass

from .archive import Archive
from .codebook import model_entropy
from .wire import unpack_frame


@dataclass(frozen=True)
class FrameSummary:
    """目录与帧头可观察的单帧信息。"""

    index: int
    name: str
    symbols: int
    valid_bits: int
    payload_bytes: int
    wire_bytes: int


@dataclass(frozen=True)
class ArchiveSummary:
    """归档级检查结果，不触碰未访问帧的位流语义。"""

    class_count: int
    symbol_universe: int
    list_count: int
    frames: tuple[FrameSummary, ...]
    entropy_bits: float | None


def inspect_archive(archive: Archive, class_weights: tuple[int, ...] | None = None
                    ) -> ArchiveSummary:
    """遍历目录并逐帧解析帧头（校验和随之验证），返回计费与结构信息。

    未提供 ``class_weights`` 时 ``entropy_bits`` 为 ``None``：没有全局计数就
    无法计算经验熵，避免用 0.0 这类占位值误导计费判断。
    """
    summaries: list[FrameSummary] = []
    for index, entry in enumerate(archive.entries):
        segment = archive.frame(index)
        # frame() 已完成帧校验；再取一次线长度用于物理计费。
        wire_length = entry.length
        summaries.append(FrameSummary(
            index=index, name=entry.name, symbols=segment.symbol_count,
            valid_bits=segment.valid_bits, payload_bytes=len(segment.payload),
            wire_bytes=wire_length))
    entropy = (model_entropy(archive.model, class_weights)
               if class_weights is not None else None)
    return ArchiveSummary(
        class_count=archive.model.class_count,
        symbol_universe=len(archive.model.symbols),
        list_count=len(archive.model.lists),
        frames=tuple(summaries), entropy_bits=entropy)


def inspect_frame_bytes(blob: bytes) -> FrameSummary:
    """对独立帧段文件做检查（用于 CLI 的 frame 子命令）。"""
    symbol_count, payload, valid_bits = unpack_frame(blob)
    return FrameSummary(index=0, name='<single>', symbols=symbol_count,
                        valid_bits=valid_bits, payload_bytes=len(payload),
                        wire_bytes=len(blob))
