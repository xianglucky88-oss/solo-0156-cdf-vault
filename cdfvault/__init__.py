"""Integer conditional entropy coding for discrete model artifacts."""
from .alphabet import Alphabet
from .archive_decode import decode_archive
from .archive_read import open_archive
from .archive_write import write_archive
from .decode import decode_frame
from .economics import bit_budget
from .encode import encode_frame
from .frame_wire import pack_frame, unpack_frame
from .inspection import inspect_archive
from .model_wire import pack_model, unpack_model
from .range_read import decode_frames
from .search_precision import precision_trials
from .training import train
# Soft mixture codec: category probabilities replace the single hard category.
from .soft_archive_read import SoftArchive, open_soft_archive
from .soft_archive_write import write_soft_archive
from .soft_decode import decode_soft_frame, read_soft_frame
from .soft_economics import SoftBitBudget, soft_bit_budget
from .soft_encode import encode_soft_frame
from .soft_entropy import soft_expected_bits
from .soft_frame import SoftFrame
from .soft_frame_wire import integrity_digest, pack_soft_frame, unpack_soft_frame
from .soft_inspection import SoftFrameSummary, inspect_soft_archive
from .soft_model_meta import model_digest as soft_model_digest
from .soft_model_wire import pack_soft_model, unpack_soft_model
from .soft_range_read import decode_soft_archive, decode_soft_frames
from .soft_train import train_soft
from .soft_training import SoftModel, fit_soft_model
from .soft_weights import (WEIGHT_TOTAL, canonical_weights, pack_weights,
                           scale_vector, unpack_weights, weight_stream_digest)
