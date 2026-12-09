"""MSB-first fixed-width packing of phrase identifiers."""


class BitWriter:
    def __init__(self):
        self._bytes = bytearray()
        self._partial = 0
        self.count = 0

    def write(self, bit):
        self._partial = (self._partial << 1) | bit
        self.count += 1
        if self.count % 8 == 0:
            self._bytes.append(self._partial)
            self._partial = 0

    def result(self):
        missing = (-self.count) % 8
        tail = bytes([self._partial << missing]) if missing else b''
        return bytes(self._bytes) + tail, self.count


def validate_payload(data, bits):
    if type(bits) is not int or bits < 0 or len(data) != (bits + 7) // 8:
        raise ValueError('inconsistent phrase-id payload length')
    if bits % 8 and data[-1] & ((1 << (8 - bits % 8)) - 1):
        raise ValueError('nonzero padding bits in phrase-id payload')


def pack_ids(ids, width):
    ids = tuple(ids)
    if type(width) is not int or width < 1:
        raise ValueError('phrase id width must be a positive integer')
    limit = 1 << width
    writer = BitWriter()
    for phrase_id in ids:
        if type(phrase_id) is not int or phrase_id < 0 or phrase_id >= limit:
            raise ValueError('phrase id outside fixed-width field')
        for shift in range(width - 1, -1, -1):
            writer.write((phrase_id >> shift) & 1)
    return writer.result()


def unpack_ids(data, width, count):
    if type(width) is not int or width < 1 or type(count) is not int or count < 0:
        raise ValueError('invalid phrase-id field parameters')
    bits = width * count
    validate_payload(data, bits)
    values = []
    position = 0
    for _ in range(count):
        value = 0
        for _ in range(width):
            index, shift = divmod(position, 8)
            position += 1
            bit = (data[index] >> (7 - shift)) & 1 if position - 1 < bits else 0
            value = (value << 1) | bit
        values.append(value)
    return tuple(values)


def id_width(phrase_count):
    if type(phrase_count) is not int or phrase_count < 1:
        raise ValueError('phrase count must be positive')
    return max(1, (phrase_count - 1).bit_length())
