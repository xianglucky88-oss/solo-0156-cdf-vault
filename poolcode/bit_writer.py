"""高位在前的位写入器。"""


class BitWriter:
    """把 0/1 位累积成字节串，显式记录有效位数，不依赖物理长度推断。"""

    __slots__ = ('_bytes', '_current', '_count')

    def __init__(self) -> None:
        self._bytes = bytearray()
        self._current = 0
        self._count = 0

    def write_bit(self, bit: int) -> None:
        if bit not in (0, 1):
            raise ValueError(f'位只能是 0 或 1，得到 {bit}')
        self._current = (self._current << 1) | bit
        self._count += 1
        if self._count == 8:
            self._bytes.append(self._current)
            self._current = 0
            self._count = 0

    def write_bits(self, bits: str) -> None:
        for bit in bits:
            self.write_bit(int(bit))

    def finish(self) -> tuple[bytes, int]:
        """返回 ``(字节串, 有效位数)``，末字节空位补零。"""
        padded = self._current
        if self._count:
            padded = self._current << (8 - self._count)
            body = bytes(self._bytes + bytearray([padded]))
        else:
            body = bytes(self._bytes)
        return body, self.total_bits

    @property
    def total_bits(self) -> int:
        return len(self._bytes) * 8 + self._count
