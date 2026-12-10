from bisect import bisect_right
from .limits import MAX_CONTEXTS, MAX_MODEL_CELLS


def context_count(size, order):
    if type(order) is not int or order < 0:
        raise ValueError('invalid history order')
    total, width = 1, 1
    for _ in range(order):
        width *= size
        total += width
        if total > MAX_CONTEXTS or total * size > MAX_MODEL_CELLS:
            raise ValueError('history order exceeds context limits')
    return total


def offsets(size, order):
    # Identity layout: histories of length `depth` occupy ids
    # [offsets[depth], offsets[depth] + size ** depth), ordered as base-`size` digits.
    result = [0] * (order + 1)
    width = 1
    for depth in range(1, order + 1):
        result[depth] = result[depth - 1] + width
        width *= size
    return result


class ContextWindow:
    __slots__ = ('size', 'order', '_offsets', '_modulus', '_depth', '_value')

    def __init__(self, size, order, depth=0, value=0):
        self.size = size
        self.order = order
        self._offsets = offsets(size, order)
        self._modulus = size ** order
        self._depth = depth
        self._value = value

    @property
    def id(self):
        return self._offsets[self._depth] + self._value

    def push(self, symbol):
        if self._depth < self.order:
            self._value = self._value * self.size + symbol
            self._depth += 1
        elif self.order:
            self._value = (self._value * self.size + symbol) % self._modulus
        return self.id


def history_window(alphabet, order, history):
    window = ContextWindow(alphabet.size, order)
    recent = tuple(history)[-order:] if order else ()
    for symbol in recent:
        window.push(alphabet.validate(symbol))
    return window


def primer_window(size, order, primer):
    if type(primer) is not int or not 0 <= primer < context_count(size, order):
        raise ValueError('frame primer outside model contexts')
    marks = offsets(size, order)
    depth = bisect_right(marks, primer) - 1
    return ContextWindow(size, order, depth, primer - marks[depth])
