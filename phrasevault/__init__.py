"""Shared phrase model, posterior expected counts, Viterbi cuts and archives.

Public entry points
-------------------
``PhraseVocabulary``
    Ordered phrase table; every singleton symbol must be present.
``PhraseModel``
    Positive phrase distribution with caller-precision frequencies.
``fit_phrases`` / ``train_phrases``
    Fit the self-consistent shared model (EM fixed point with positive
    pseudocounts).
``shared_model`` / ``build_shared_model``
    One-shot model from the posterior counts under a given initial model.
``posterior_expected_counts`` / ``expected_counts``
    Posterior expected phrase frequencies via forward-backward.
``update_phrase_model``
    One expectation + pseudocount + normalization update.
``best_segmentation`` / ``segment_frame`` / ``segment_all``
    Highest-probability legal segmentation (Viterbi).
``write_phrase_archive`` / ``open_phrase_archive``
    Binary archive of the best cuts with the shared model.
``decode_phrase_frame`` / ``decode_phrase_archive``
    Lossless reconstruction of raw symbol strings.
``inspect_phrase_archive`` / ``PhraseArchive`` / ``PhraseFrameSummary``
``pack_phrase_model`` / ``unpack_phrase_model`` / ``phrase_model_digest``
``dumps_json_archive`` / ``loads_json_archive`` / ``model_to_dict`` / ``model_from_dict``
"""
from .archive import (PhraseArchive, PhraseFrameSummary, decode_phrase_archive,
                     decode_phrase_frame, inspect_phrase_archive, open_phrase_archive,
                     write_phrase_archive)
from .expected import expected_counts, posterior_expected_counts
from .jsonio import (archive_from_dict, archive_to_dict, dumps_json_archive,
                      loads_json_archive, model_from_dict, model_to_dict)
from .model import PhraseModel, build_model, coerce_initial_probabilities
from .precision import normalize_weights, quantize_frequencies
from .segment import (Segmentation, best_segmentation, best_segmentation_by_enumeration,
                      enumerate_segmentations, segment_all, segment_frame)
from .training import FitResult, build_shared_model, fit_phrases, shared_model, train_phrases, update_phrase_model
from .vocabulary import PhraseVocabulary, coerce_frames, coerce_vocabulary
from .wire import (PhraseFrame, pack_phrase_frame, pack_phrase_model,
                   phrase_model_digest, unpack_phrase_frame, unpack_phrase_model)

__all__ = [
    'PhraseVocabulary', 'PhraseModel', 'FitResult', 'Segmentation', 'PhraseArchive',
    'PhraseFrame', 'PhraseFrameSummary', 'build_model',
    'fit_phrases', 'train_phrases', 'shared_model', 'build_shared_model',
    'update_phrase_model', 'posterior_expected_counts', 'expected_counts',
    'coerce_initial_probabilities', 'quantize_frequencies', 'normalize_weights',
    'best_segmentation', 'segment_frame', 'segment_all',
    'best_segmentation_by_enumeration', 'enumerate_segmentations',
    'write_phrase_archive', 'open_phrase_archive', 'decode_phrase_frame',
    'decode_phrase_archive', 'inspect_phrase_archive',
    'pack_phrase_model', 'unpack_phrase_model', 'pack_phrase_frame',
    'unpack_phrase_frame', 'phrase_model_digest',
    'model_to_dict', 'model_from_dict', 'archive_to_dict', 'archive_from_dict',
    'dumps_json_archive', 'loads_json_archive',
    'coerce_vocabulary', 'coerce_frames',
]
