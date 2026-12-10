"""高位在前的位读取器，带越界与有效位校验。"""


class BitReader:
    """按声明的有效位数读取，超出有效位或字节范围一律报错。"""

    __slots__ = ('_data', '_limit', '_position')

    def __init__(self, data: bytes, valid_bits: int) -> None:
        if valid_bits < 0 or valid_bits > len(data) * 8:
            raise ValueError(
                f'有效位数 {valid_bits} 超出物理字节容量 {len(data) * 8}')
        self._data = bytes(data)
        self._limit = valid_bits
        self._position = 0

    @property
    def remaining(self) -> int:
        return self._limit - self._position

    def read_bit(self) -> int:
        if self._position >= self._limit:
            raise ValueError('位流已耗尽，声明的符号数与归档内容不一致')
        byte = self._data[self._position >> 3]
        bit = (byte >> (7 - (self._position & 7))) & 1
        self._position += 1
        return bit

    def expect_end(self) -> None:
        if self._position != self._limit:
            raise ValueError('帧解码后仍有未消费的有效位，帧边界可能已损坏')


def validate_bits(data: bytes, valid_bits: int) -> None:
    """外部数据进入读取器前的独立校验入口。"""
    if not isinstance(valid_bits, int) or isinstance(valid_bits, bool):
        raise ValueError('有效位数必须是整数')
    if valid_bits < 0 or valid_bits > len(data) * 8:
        raise ValueError('有效位数与物理字节长度不匹配')
    # 末字节填充位必须为零，避免把不同填充当作合法归档接受。
    if valid_bits & 7:
        last = data[-1]
        if last & ((1 << (8 - (valid_bits & 7))) - 1):
            raise ValueError('末字节填充位非零，帧已损坏或有效位声明错误')
