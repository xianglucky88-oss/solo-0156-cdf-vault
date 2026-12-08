from dataclasses import dataclass
from .economics import bit_budget
from .model_wire import pack_model
from .training import train


@dataclass(frozen=True, slots=True)
class Trial:
    precision: int
    model: object
    validation: object
    total_bits: int


def precision_trials(alphabet, context_count, training, holdout, precisions):
    training = tuple((tuple(symbols), tuple(contexts)) for symbols, contexts in training)
    holdout = tuple(tuple(stream) for stream in holdout)
    trials = []
    for precision in precisions:
        model = train(alphabet, context_count, training, precision=precision)
        budget = bit_budget(model, *holdout)
        trials.append(Trial(precision, model, budget, 8 * len(pack_model(model)) + budget.wire_bits))
    return tuple(sorted(trials, key=lambda trial: (trial.total_bits, trial.validation.payload_bits, trial.precision)))
