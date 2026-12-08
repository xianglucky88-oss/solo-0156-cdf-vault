from dataclasses import dataclass
from .alphabet import Alphabet
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS


@dataclass(frozen=True, slots=True)
class Model:
    alphabet: Alphabet
    tables: tuple

    def __post_init__(self):
        tables = tuple(self.tables)
        if (not 1 <= len(tables) <= MAX_CONTEXTS
                or len(tables) * self.alphabet.size > MAX_MODEL_CELLS
                or any(len(table.frequencies) != self.alphabet.size for table in tables)):
            raise ValueError('tables must cover a shared alphabet')
        object.__setattr__(self, 'tables', tables)
