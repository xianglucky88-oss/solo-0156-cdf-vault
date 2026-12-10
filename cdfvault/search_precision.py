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


def precision_trials(alphabet, order, training, holdout, precisions):
    training = tuple(tuple(stream) for stream in training)
    holdout = tuple(holdout)
    trials = []
    for precision in precisions:
        model = train(alphabet, order, training, precision=precision)
        budget = bit_budget(model, holdout)
        trials.append(Trial(precision, model, budget, 8 * len(pack_model(model)) + budget.wire_bits))
    return tuple(sorted(trials, key=lambda trial: (trial.total_bits, trial.validation.payload_bits, trial.precision)))
