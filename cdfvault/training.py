from .cdf import CDF
from .histogram import histogram
from .limits import MAX_TABLES
from .model import Model
from .quantization import quantize
from .sharing import shared_tables


def train(alphabet, context_count, sequences, *, precision=4096, max_tables=None):
    counts = histogram(alphabet, context_count, sequences)
    if max_tables is None:
        max_tables = context_count
    if type(max_tables) is not int or not 1 <= max_tables <= MAX_TABLES:
        raise ValueError('table limit outside model range')
    tables, assignment = shared_tables(counts, precision, max_tables)
    return Model(alphabet, tuple(CDF(table) for table in tables), assignment)
