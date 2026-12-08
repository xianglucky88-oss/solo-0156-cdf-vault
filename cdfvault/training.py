from .cdf import CDF
from .histogram import histogram
from .model import Model
from .quantization import quantize


def train(alphabet, context_count, sequences, *, precision=4096):
    counts = histogram(alphabet, context_count, sequences)
    return Model(alphabet, tuple(CDF(quantize(table, precision)) for table in counts))
