"""Phrase vocabulary: ordered phrase tuples covering every single symbol."""
from dataclasses import dataclass, field

from .limits import MAX_ALPHABET_SIZE, MAX_FRAME_LENGTH, MAX_PHRASES, MAX_PHRASE_LENGTH


def as_symbol(symbol):
    if type(symbol) is not int:
        raise ValueError('symbols must be zero-based integer indices')
    return symbol


@dataclass(frozen=True, slots=True)
class PhraseVocabulary:
    """An ordered, unique collection of non-empty symbol tuples.

    The vocabulary must contain every singleton ``(s,)`` for
    ``0 <= s < alphabet_size`` so that every raw symbol string has at least
    one legal segmentation (the all-singleton cut).  Phrase order is the
    phrase identifier order and is part of the model identity.
    """

    phrases: tuple[tuple[int, ...], ...]
    alphabet_size: int
    index: dict[tuple[int, ...], int] = field(init=False, compare=False, repr=False)
    lengths: tuple[int, ...] = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        phrases = tuple(self.phrases)
        if not phrases:
            raise ValueError('phrase vocabulary must not be empty')
        if type(self.alphabet_size) is not int or not 1 <= self.alphabet_size <= MAX_ALPHABET_SIZE:
            raise ValueError('alphabet size out of range')
        normalized = []
        seen = set()
        highest = -1
        for phrase in phrases:
            if isinstance(phrase, (str, bytes)) or not isinstance(phrase, (tuple, list)):
                raise ValueError('each phrase must be a non-empty tuple/list of symbols')
            if not 1 <= len(phrase) <= MAX_PHRASE_LENGTH:
                raise ValueError('phrase length out of range')
            symbols = tuple(as_symbol(symbol) for symbol in phrase)
            if any(symbol < 0 for symbol in symbols):
                raise ValueError('phrase symbols must be non-negative')
            highest = max(highest, max(symbols))
            if symbols in seen:
                raise ValueError('duplicate phrase in vocabulary')
            seen.add(symbols)
            normalized.append(symbols)
        if highest + 1 > self.alphabet_size:
            raise ValueError('phrase contains symbols outside the alphabet')
        if len(normalized) > MAX_PHRASES:
            raise ValueError('too many phrases')
        index = {phrase: i for i, phrase in enumerate(normalized)}
        for symbol in range(self.alphabet_size):
            if (symbol,) not in index:
                raise ValueError('vocabulary must cover every single symbol')
        object.__setattr__(self, 'phrases', tuple(normalized))
        object.__setattr__(self, 'index', index)
        object.__setattr__(self, 'lengths', tuple(sorted({len(phrase) for phrase in normalized})))

    @classmethod
    def from_phrases(cls, phrases, alphabet_size=None):
        phrases = tuple(tuple(phrase) for phrase in phrases)
        if alphabet_size is None:
            alphabet_size = max((symbol for phrase in phrases for symbol in phrase), default=-1) + 1
        return cls(phrases, alphabet_size)

    @property
    def phrase_count(self):
        return len(self.phrases)

    def phrase_id(self, phrase):
        return self.index[tuple(phrase)]

    def check_frame(self, frame):
        symbols = tuple(frame)
        if len(symbols) > MAX_FRAME_LENGTH:
            raise ValueError('frame too long')
        result = []
        for symbol in symbols:
            symbol = as_symbol(symbol)
            if not 0 <= symbol < self.alphabet_size:
                raise ValueError('symbol outside alphabet')
            result.append(symbol)
        return tuple(result)


def coerce_vocabulary(vocabulary):
    if isinstance(vocabulary, PhraseVocabulary):
        return vocabulary
    if isinstance(vocabulary, dict):
        raise ValueError('vocabulary must be an ordered sequence of phrases, not a mapping')
    return PhraseVocabulary.from_phrases(vocabulary)


def coerce_frames(frames, vocabulary):
    return tuple(vocabulary.check_frame(frame) for frame in frames)
