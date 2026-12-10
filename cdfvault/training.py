from .cdf import CDF
from .histogram import histogram
from .model import Model
from .quantization import quantize


def train(alphabet, order, streams, *, precision=4096):
    counts = histogram(alphabet, order, streams)
    return Model(alphabet, order, tuple(CDF(quantize(table, precision)) for table in counts))
