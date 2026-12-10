"""poolcode — 多站联合学习共享码字的最小经验熵编码库。

公开 API 分五组：

* 统计：``SiteStats``、``local_stats``、``merge_stats``、``pack_stats``、
  ``unpack_stats``；
* 学习：``train``、``TrainingResult``、``SolverLimit``、``DEFAULT_MAX_NODES``；
* 模型：``Model``、``canonical_codewords``、``model_entropy``、
  ``pack_model``、``unpack_model``；
* 编解码：``encode_frame``、``decode_frame``、``write_archive``、
  ``open_archive``、``decode_archive``、``Archive``、``Frame``；
* 检查：``inspect_archive``、``inspect_frame_bytes``、``ArchiveSummary``、
  ``FrameSummary``。
"""
from .archive import (Archive, Frame, decode_archive, model_from_archive,
                      open_archive, write_archive)
from .chromatic import SolverLimit
from .codebook import Model, canonical_codewords, model_entropy
from .codec import decode_frame, encode_frame
from .graph import CoGraph, build_graph
from .inspection import ArchiveSummary, FrameSummary, inspect_archive, inspect_frame_bytes
from .stats import (SiteStats, local_stats, merge_stats, pack_stats,
                    unpack_stats)
from .training import DEFAULT_MAX_NODES, TrainingResult, train
from .wire import (ARCHIVE_MAGIC, FRAME_MAGIC, MODEL_MAGIC, ArchiveEntry,
                   WireError, pack_archive, pack_frame, pack_model,
                   unpack_archive, unpack_frame, unpack_model)

__all__ = [
    'ARCHIVE_MAGIC', 'Archive', 'ArchiveEntry', 'ArchiveSummary',
    'CoGraph', 'DEFAULT_MAX_NODES', 'FRAME_MAGIC',
    'Frame', 'FrameSummary', 'MODEL_MAGIC', 'Model', 'SiteStats',
    'SolverLimit', 'TrainingResult', 'WireError',
    'build_graph', 'canonical_codewords', 'decode_archive', 'decode_frame',
    'encode_frame', 'inspect_archive', 'inspect_frame_bytes', 'local_stats',
    'merge_stats', 'model_entropy', 'model_from_archive', 'open_archive',
    'pack_archive', 'pack_frame', 'pack_model', 'pack_stats', 'train',
    'unpack_archive', 'unpack_frame', 'unpack_model', 'unpack_stats',
    'write_archive',
]
