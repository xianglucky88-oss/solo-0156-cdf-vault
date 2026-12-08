def validate_bits(data, count):
    if type(count) is not int or count < 1 or len(data) != (count + 7) // 8:
        raise ValueError('inconsistent payload bit length')
    if count % 8 and data[-1] & ((1 << (8 - count % 8)) - 1):
        raise ValueError('nonzero padding bits')


class BitReader:
    def __init__(self, data, count):
        validate_bits(data, count)
        self._data = data
        self._count = count
        self.position = 0

    def read(self):
        if self.position >= self._count:
            return 0  # The arithmetic code has an implicit zero extension.
        index, shift = divmod(self.position, 8)
        self.position += 1
        return (self._data[index] >> (7 - shift)) & 1
