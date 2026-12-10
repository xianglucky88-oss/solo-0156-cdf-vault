from dataclasses import dataclass
from .alphabet import Alphabet
from .context import context_count


@dataclass(frozen=True, slots=True)
class Model:
    alphabet: Alphabet
    order: int
    tables: tuple

    def __post_init__(self):
        tables = tuple(self.tables)
        if (len(tables) != context_count(self.alphabet.size, self.order)
                or any(len(table.frequencies) != self.alphabet.size for table in tables)):
            raise ValueError('tables must match the histories of the shared alphabet')
        object.__setattr__(self, 'tables', tables)
