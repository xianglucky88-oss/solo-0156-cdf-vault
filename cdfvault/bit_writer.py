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
