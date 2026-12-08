from dataclasses import dataclass
from .model_identity import model_digest


@dataclass(frozen=True, slots=True)
class FrameSummary:
    index: int
    symbols: int
    payload_bits: int
    wire_bytes: int
    context_id: str


def inspect_archive(archive):
    summaries = []
    expected = model_digest(archive.model)
    for index, (start, stop) in enumerate(archive.spans):
        frame = archive.frame(index)
        if frame.model_id != expected:
            raise ValueError(f'frame {index} uses another model')
        summaries.append(FrameSummary(index, frame.symbols, frame.bits, stop - start, frame.context_id.hex()))
    return tuple(summaries)
