"""Inspection summaries for soft archives."""
from dataclasses import dataclass
from .soft_model_meta import model_digest


@dataclass(frozen=True, slots=True)
class SoftFrameSummary:
    index: int
    symbols: int
    payload_bits: int
    weight_bytes: int
    wire_bytes: int
    weight_id: str


def inspect_soft_archive(archive):
    summaries = []
    expected = model_digest(archive.model)
    for index, (start, stop) in enumerate(archive.spans):
        frame = archive.frame(index)
        if frame.model_id != expected:
            raise ValueError(f'frame {index} uses another model')
        summaries.append(SoftFrameSummary(index, frame.symbols, frame.bits,
                                          len(frame.weight_bytes), stop - start,
                                          frame.weight_id.hex()))
    return tuple(summaries)
