"""JSON interchange for phrase models and segmentation archives.

The JSON form stores the shared model (phrase order + caller-precision
frequencies) and, per frame, the Viterbi phrase-id sequence.  Concatenating
the referenced phrases restores the original symbol string exactly.
"""
import json

from .limits import JSON_FORMAT
from .model import PhraseModel
from .bitpack import id_width
from .segment import best_segmentation
from .vocabulary import PhraseVocabulary


def model_to_dict(model):
    return {
        'format': JSON_FORMAT,
        'kind': 'phrase-model',
        'alphabet_size': model.vocabulary.alphabet_size,
        'phrases': [list(phrase) for phrase in model.vocabulary.phrases],
        'precision': model.precision,
        'pseudocount': model.pseudocount,
        'frequencies': [int(f) if model.precision is not None else float(f)
                        for f in model.frequencies],
    }


def model_from_dict(doc):
    if not isinstance(doc, dict) or doc.get('format') != JSON_FORMAT \
            or doc.get('kind') != 'phrase-model':
        raise ValueError('unsupported phrase model JSON document')
    vocabulary = PhraseVocabulary([tuple(p) for p in doc['phrases']],
                                  int(doc['alphabet_size']))
    precision = doc.get('precision')
    pseudocount = float(doc.get('pseudocount', 1.0))
    frequencies = tuple(doc['frequencies'])
    return PhraseModel(vocabulary, frequencies, precision, pseudocount)


def archive_to_dict(frames, model):
    cut_model = model.precision_view() if model.precision is not None else model
    frame_docs = []
    for frame in frames:
        segmentation = best_segmentation(frame, cut_model)
        frame_docs.append({
            'symbol_count': len(segmentation.frame),
            'phrase_ids': list(segmentation.phrase_ids),
        })
    return {'format': JSON_FORMAT, 'kind': 'phrase-archive',
            'model': model_to_dict(cut_model), 'frames': frame_docs}


def archive_from_dict(doc):
    if not isinstance(doc, dict) or doc.get('format') != JSON_FORMAT \
            or doc.get('kind') != 'phrase-archive':
        raise ValueError('unsupported phrase archive JSON document')
    model = model_from_dict(doc['model'])
    frames = []
    for frame_doc in doc['frames']:
        ids = tuple(int(pid) for pid in frame_doc['phrase_ids'])
        width = id_width(model.vocabulary.phrase_count)
        if any(pid >= (1 << width) for pid in ids):
            raise ValueError('phrase id outside vocabulary width')
        symbols = []
        for pid in ids:
            symbols.extend(model.vocabulary.phrases[pid])
        if len(symbols) != int(frame_doc['symbol_count']):
            raise ValueError('JSON frame segmentation does not cover symbol count')
        frames.append((tuple(symbols), ids))
    return model, tuple(frames)


def dumps_json_archive(frames, model):
    return json.dumps(archive_to_dict(frames, model), ensure_ascii=False, sort_keys=True)


def loads_json_archive(text):
    return archive_from_dict(json.loads(text))
