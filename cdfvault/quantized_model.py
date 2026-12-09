"""Learned ordered quantization plus conditional codeword training.

The quantizer converts real-valued features into ordered integer codewords;
nothing outside this module needs to see a real value.  A reader that has the
packed model block can recover the reconstruction value of every codeword, so
archives can be read without the calibration data.
"""
from dataclasses import dataclass, field
from struct import Struct

from .alphabet import Alphabet
from .cdf import CDF
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS, MAX_TOTAL
from .model import Model
from .quantization import quantize
from .quantizer import Quantizer, Samples, aggregate_samples, codeword_counts, quantizer_from_samples

_HEADER = Struct('>4sIIII')
_VALUE = Struct('>d')
_COUNT = Struct('>I')
_DEFAULT_PRECISION = 4096


@dataclass(frozen=True, slots=True)
class QuantizedModel:
    """A shared ordered quantizer bound to this batch's conditional tables."""

    quantizer: Quantizer
    model: Model
    samples: Samples = field(compare=False)

    def __post_init__(self):
        if not isinstance(self.quantizer, Quantizer):
            raise ValueError('quantizer must be a Quantizer')
        if not isinstance(self.model, Model):
            raise ValueError('model must be a Model')
        if not isinstance(self.samples, Samples):
            raise ValueError('samples must be a Samples instance')
        if self.model.alphabet.size != self.quantizer.codewords:
            raise ValueError('model alphabet must cover every codeword')
        if len(self.model.tables) != self.samples.contexts:
            raise ValueError('model contexts must match calibration contexts')

    @property
    def contexts(self):
        return len(self.model.tables)

    @property
    def codewords(self):
        return self.quantizer.codewords

    def encode(self, features):
        return self.quantizer.encode_stream(features)

    def decode(self, codewords):
        return self.quantizer.decode_stream(codewords)


def quantized_model_digest(quantized_model):
    """Frame identity over the intervals, reconstruction values, and tables."""
    from hashlib import sha256
    if not isinstance(quantized_model, QuantizedModel):
        raise ValueError('expected a QuantizedModel')
    return sha256(pack_quantized_model(quantized_model)).digest()


def train_quantizer(codewords, context_count, sequences, *, weight, precision=None):
    """Learn one shared quantizer and the conditional codeword tables for it.

    ``sequences`` is any iterable of ``(features, contexts)`` pairs, one per
    station.  The method is deliberately insensitive to station segmentation:
    every pair is folded into a canonical (feature, context) histogram, and
    the optimiser runs on that aggregate.  Empty stations contribute nothing,
    so dropping them does not change the model either.
    """
    samples = aggregate_samples(sequences, context_count)
    quantizer = quantizer_from_samples(codewords, weight, samples)
    if precision is None:
        precision = max(_DEFAULT_PRECISION, codewords)
    if type(precision) is not int or not codewords <= precision <= MAX_TOTAL:
        raise ValueError('precision cannot represent every codeword')
    tables = tuple(CDF(quantize(row, precision)) for row in codeword_counts(samples, quantizer.thresholds))
    return QuantizedModel(quantizer, Model(Alphabet(codewords), tables), samples)


def quantized_entropy_bits(quantized_model, sequences):
    """Empirical conditional code length of this batch under the learned tables.

    This is the code-length term of the training objective: for each context,
    the entropy of the scaled integer table the archive actually stores.
    """
    from math import fsum, log2
    if not isinstance(quantized_model, QuantizedModel):
        raise ValueError('expected a QuantizedModel')
    samples = aggregate_samples(sequences, len(quantized_model.model.tables))
    tables = quantized_model.model.tables
    bits = 0.0
    for value, row in zip(samples.values, samples.counts):
        codeword = quantized_model.quantizer.encode(value)
        for context, count in enumerate(row):
            if count:
                bits += count * log2(tables[context].total / tables[context].frequencies[codeword])
    return fsum([bits])


def pack_quantized_model(quantized_model):
    """Encode intervals, reconstruction values, and conditional tables together."""
    if not isinstance(quantized_model, QuantizedModel):
        raise ValueError('expected a QuantizedModel')
    quantizer, model = quantized_model.quantizer, quantized_model.model
    codewords, contexts = quantizer.codewords, len(model.tables)
    precision = model.tables[0].total
    if any(table.total != precision for table in model.tables):
        raise ValueError('conditional tables must share one precision')
    if contexts * codewords > MAX_MODEL_CELLS:
        raise ValueError('frequency table exceeds model cell limit')
    body = bytearray(_HEADER.pack(b'QVT1', codewords, contexts, len(quantizer.thresholds), precision))
    for threshold in quantizer.thresholds:
        body.extend(_VALUE.pack(threshold))
    for value in quantizer.reconstruction:
        body.extend(_VALUE.pack(value))
    for table in model.tables:
        for frequency in table.frequencies:
            body.extend(_COUNT.pack(frequency))
    return bytes(body)


def unpack_quantized_model(data):
    """Parse a model block; readers recover reconstruction values from it alone."""
    data = bytes(data)
    if len(data) < _HEADER.size:
        raise ValueError('truncated quantized model header')
    magic, codewords, contexts, threshold_count, precision = _HEADER.unpack_from(data)
    if magic != b'QVT1' or not 1 <= contexts <= MAX_CONTEXTS or not 1 <= codewords <= MAX_TOTAL:
        raise ValueError('unsupported quantized model header')
    if threshold_count != codewords - 1 or contexts * codewords > MAX_MODEL_CELLS:
        raise ValueError('quantized model shape outside limits')
    if not codewords <= precision <= MAX_TOTAL:
        raise ValueError('precision cannot represent every codeword')
    expected = (_HEADER.size + threshold_count * _VALUE.size + codewords * _VALUE.size
                + contexts * codewords * _COUNT.size)
    if len(data) != expected:
        raise ValueError('quantized model length mismatch')
    offset = _HEADER.size
    thresholds = tuple(_VALUE.unpack_from(data, offset + i * _VALUE.size)[0]
                       for i in range(threshold_count))
    offset += threshold_count * _VALUE.size
    reconstruction = tuple(_VALUE.unpack_from(data, offset + i * _VALUE.size)[0]
                           for i in range(codewords))
    offset += codewords * _VALUE.size
    frequencies = tuple(_COUNT.unpack_from(data, offset + i * _COUNT.size)[0]
                        for i in range(contexts * codewords))
    quantizer = Quantizer(thresholds, reconstruction)
    tables = tuple(CDF(frequencies[index * codewords:(index + 1) * codewords])
                   for index in range(contexts))
    # Archives carry no raw calibration values; an empty aggregate satisfies the
    # structural checks while making that absence explicit to callers.
    return QuantizedModel(quantizer, Model(Alphabet(codewords), tables),
                          Samples((), (), (0,) * contexts, contexts))


def quantized_cost(quantized_model, sequences, *, weight):
    """Re-evaluate SSE + weight * conditional entropy on any calibration batch."""
    from .quantizer import quantization_cost
    if not isinstance(quantized_model, QuantizedModel):
        raise ValueError('expected a QuantizedModel')
    return quantization_cost(quantized_model.quantizer, len(quantized_model.model.tables), sequences,
                             weight=weight)

