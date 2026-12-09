from dataclasses import dataclass
from .alphabet import Alphabet
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS, MAX_TABLES


@dataclass(frozen=True, slots=True)
class Model:
    """A conditional model: contexts map onto a bounded pool of frequency tables.

    ``assignment[c]`` is the index into ``tables`` used for context ``c``.  Contexts
    may share a table, so the pool can be smaller than the context count.
    """
    alphabet: Alphabet
    tables: tuple
    assignment: tuple = ()

    def __post_init__(self):
        tables = tuple(self.tables)
        assignment = tuple(self.assignment) if self.assignment else tuple(range(len(tables)))
        if (not 1 <= len(tables) <= MAX_TABLES
                or len(tables) * self.alphabet.size > MAX_MODEL_CELLS
                or any(len(table.frequencies) != self.alphabet.size for table in tables)):
            raise ValueError('tables must cover a shared alphabet')
        if (type(len(assignment)) is not int or len(assignment) > MAX_CONTEXTS
                or any(type(index) is not int or not 0 <= index < len(tables) for index in assignment)):
            raise ValueError('context assignment outside table pool')
        object.__setattr__(self, 'tables', tables)
        object.__setattr__(self, 'assignment', assignment)

    @property
    def context_count(self):
        return len(self.assignment)

    def table(self, context):
        return self.tables[self.assignment[context]]
