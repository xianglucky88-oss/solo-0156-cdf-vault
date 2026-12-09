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

# Shared phrase model and phrase-segmentation archive (see PHRASE_SPEC.md and
# phrase_example.py).  The phrase subsystem lives in the stdlib-only
# ``phrasevault`` package and is re-exported here for the repository entry.
from phrasevault import (FitResult, PhraseArchive, PhraseFrame, PhraseFrameSummary,
                         PhraseModel, PhraseVocabulary, Segmentation, best_segmentation,
                         build_model, decode_phrase_archive, decode_phrase_frame,
                         dumps_json_archive, expected_counts, fit_phrases,
                         inspect_phrase_archive, loads_json_archive, open_phrase_archive,
                         pack_phrase_model, posterior_expected_counts,
                         quantize_frequencies, segment_all, segment_frame,
                         shared_model, train_phrases, unpack_phrase_model,
                         update_phrase_model, write_phrase_archive)
