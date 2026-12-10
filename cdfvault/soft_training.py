"""Shared conditional symbol distribution fitted centrally from soft records.

Every endpoint keeps its original raw records ``(symbol, category_weights)``.
A central trainer pools those records and fits one shared mixture of
categorical distributions via MAP estimation (Dirichlet prior expressed as
positive pseudo-counts).  Fitting maximizes, over the whole batch,

    sum_n log sum_c w_nc * theta[c, x_n]
        + sum_{c, s} (pseudo_cs - 1) * log(theta[c, s]),

the marginal log likelihood under the soft weights plus the log-prior term
associated with the positive pseudo-counts.  EM performs the optimization; the
central result is authoritative.
"""
from dataclasses import dataclass
from math import log
from .cdf import CDF
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS, MAX_TOTAL
from .model import Model
from .quantization import quantize
from .soft_weights import validate_vector


def _flatten(records):
    """Validate pooled endpoint records into (symbol, weight vector) pairs."""
    flat = []
    categories = None
    for record in records:
        for symbol, weights in record:
            vector = validate_vector(weights, len(weights))
            if categories is None:
                categories = len(vector)
                if not 1 <= categories <= MAX_CONTEXTS:
                    raise ValueError('category count outside model limits')
            elif len(vector) != categories:
                raise ValueError('records disagree on category count')
            flat.append((symbol, vector))
    if categories is None:
        raise ValueError('at least one endpoint record is required')
    return categories, flat


def _prior_matrix(pseudo, categories, size):
    if isinstance(pseudo, (int, float)) and not isinstance(pseudo, bool):
        value = float(pseudo)
        if not value > 0.0:
            raise ValueError('pseudo-counts must be positive')
        return [[value] * size for _ in range(categories)]
    matrix = [[float(x) for x in row] for row in pseudo]
    if (len(matrix) != categories or any(len(row) != size for row in matrix)
            or any(not x > 0.0 for row in matrix for x in row)):
        raise ValueError('pseudo-count matrix must be positive and match the model shape')
    return matrix


def _objective(flat, theta, prior):
    total = 0.0
    for symbol, weights in flat:
        total += log(sum(weight * theta[category][symbol] for category, weight in enumerate(weights)))
    for category, row in enumerate(prior):
        for symbol, alpha in enumerate(row):
            total += (alpha - 1.0) * log(theta[category][symbol])
    return total


def fit_soft_model(alphabet, records, *, pseudo=1.0, precision=4096,
                   max_iterations=200, tolerance=1e-9):
    """Central MAP fit. ``records`` is an iterable of per-endpoint record lists.

    Returns the trained hard component tables, a :class:`SoftModel` view, and
    the EM convergence history (per-iteration objective values in nats).
    """
    size = alphabet.size
    categories, flat = _flatten(records)
    if categories * size > MAX_MODEL_CELLS:
        raise ValueError('mixture tables exceed model cell limit')
    prior = _prior_matrix(pseudo, categories, size)

    # M-step initialization: uniform categorical components, then one EM pass.
    theta = [[1.0 / size] * size for _ in range(categories)]
    history = []
    previous = None
    for _ in range(max_iterations):
        responsibility = [None] * len(flat)
        for index, (symbol, weights) in enumerate(flat):
            mass = sum(weight * theta[category][symbol] for category, weight in enumerate(weights))
            if mass <= 0.0:
                raise ValueError('degenerate mixture has zero probability for a record')
            responsibility[index] = tuple(weight * theta[category][symbol] / mass
                                           for category, weight in enumerate(weights))
        counts = [[prior[category][symbol] for symbol in range(size)] for category in range(categories)]
        for (symbol, _), posterior in zip(flat, responsibility):
            for category, share in enumerate(posterior):
                counts[category][symbol] += share
        for category in range(categories):
            normalizer = sum(counts[category])
            theta[category] = [counts[category][symbol] / normalizer for symbol in range(size)]
        score = _objective(flat, theta, prior)
        history.append(score)
        if previous is not None and abs(score - previous) <= tolerance * max(1.0, abs(previous)):
            break
        previous = score

    tables = tuple(CDF(quantize(_integer_shares(theta[category], precision), precision))
                   for category in range(categories))
    model = SoftModel(alphabet, tables, precision, tuple(history), _prior_summary(prior))
    return tables, model, tuple(history)


def _integer_shares(probabilities, precision):
    """Floor probabilities to integer counts; quantize redistributes the rest."""
    return [max(0, int(probability * precision)) for probability in probabilities]


def _prior_summary(prior):
    flat_values = [value for row in prior for value in row]
    if all(value == flat_values[0] for value in flat_values):
        return flat_values[0]
    return tuple(tuple(row) for row in prior)


@dataclass(frozen=True, slots=True)
class SoftModel:
    """A shared mixture of integer conditional tables plus fitting metadata."""
    alphabet: object
    tables: tuple
    precision: int
    history: tuple
    pseudo: object

    def __post_init__(self):
        tables = tuple(self.tables)
        if (not tables or len(tables) > MAX_CONTEXTS
                or len(tables) * self.alphabet.size > MAX_MODEL_CELLS
                or any(len(table.frequencies) != self.alphabet.size for table in tables)
                or any(table.total > MAX_TOTAL for table in tables)):
            raise ValueError('soft model tables must cover a shared alphabet')
        object.__setattr__(self, 'tables', tables)

    @property
    def categories(self):
        return len(self.tables)

    def hard_model(self):
        """The component tables as a regular hard-context :class:`Model`."""
        return Model(self.alphabet, self.tables)

    def objective_nats(self):
        return self.history[-1]
