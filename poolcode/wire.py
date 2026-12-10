"""模型与归档的确定性线格式。

所有多字节整数使用大端；长度字段为 4 字节无符号整数，偏移为 8 字节。
任何截断、越界、魔术字不符或校验和不匹配都抛出 ``ValueError``，归档不做
静默容错。

布局：

模型段 ``PCMD``
    magic(4) version(u16) symbols(u32) 每项 symbol(u32) class(u32)
    codewords(u32) 每项 length(u8)+bytes；lists(u32) 每项 len(u32)+symbol(u32)*
    sha256(32)，覆盖此前全部字节。

帧段 ``PCFR``（单帧文件或归档内帧体同构）
    magic(4) symbol_count(u32) valid_bits(u64) payload_len(u32) payload bytes
    sha256(32)。

归档 ``PCAR``
    magic(4) version(u16) model_len(u64) 模型段
    frame_count(u32) name_len(u8)+name bytes、offset(u64)、length(u64) 每帧
    依次拼接的帧段；sha256(32) 覆盖整个归档此前内容。
"""
import hashlib

from .codebook import Model
from .symbols import normalize_symbol

MODEL_MAGIC = b'PCMD'
FRAME_MAGIC = b'PCFR'
ARCHIVE_MAGIC = b'PCAR'
WIRE_VERSION = 1
_CHECKSUM_SIZE = hashlib.sha256().digest_size


class WireError(ValueError):
    """线格式非法时的专用错误类型。"""


def _u16(value: int) -> bytes:
    return value.to_bytes(2, 'big')


def _u32(value: int) -> bytes:
    if not 0 <= value <= 0xFFFFFFFF:
        raise WireError(f'32 位字段越界: {value}')
    return value.to_bytes(4, 'big')


def _u64(value: int) -> bytes:
    if not 0 <= value <= 0xFFFFFFFFFFFFFFFF:
        raise WireError(f'64 位字段越界: {value}')
    return value.to_bytes(8, 'big')


def _take(blob: bytes, offset: int, size: int, what: str) -> tuple[bytes, int]:
    end = offset + size
    if end > len(blob):
        raise WireError(f'{what} 处归档被截断')
    return blob[offset:end], end


def _take_u(blob: bytes, offset: int, size: int, what: str) -> tuple[int, int]:
    chunk, offset = _take(blob, offset, size, what)
    return int.from_bytes(chunk, 'big'), offset


def _checksum(body: bytes) -> bytes:
    return hashlib.sha256(body).digest()


def pack_model(model: Model) -> bytes:
    """序列化模型，结尾附加覆盖正文的 SHA-256。"""
    body = bytearray(MODEL_MAGIC)
    body += _u16(WIRE_VERSION)
    body += _u32(len(model.symbols))
    for symbol, color in zip(model.symbols, model.class_of):
        body += _u32(symbol)
        body += _u32(color)
    body += _u32(len(model.codewords))
    for code in model.codewords:
        raw = code.encode('ascii')
        body += len(raw).to_bytes(1, 'big')
        body += raw
    body += _u32(len(model.lists))
    for candidate in model.lists:
        body += _u32(len(candidate))
        for symbol in candidate:
            body += _u32(symbol)
    return bytes(body) + _checksum(bytes(body))


def unpack_model(blob: bytes) -> Model:
    """解析并完整校验模型段。"""
    offset = 0
    magic, offset = _take(blob, offset, 4, '模型魔术字')
    if magic != MODEL_MAGIC:
        raise WireError('模型魔术字不符')
    if len(blob) < _CHECKSUM_SIZE:
        raise WireError('模型段长度不足以容纳校验和')
    body, checksum = blob[:-_CHECKSUM_SIZE], blob[-_CHECKSUM_SIZE:]
    if _checksum(body) != checksum:
        raise WireError('模型校验和不匹配')
    version, offset = _take_u(blob, offset, 2, '模型版本')
    if version != WIRE_VERSION:
        raise WireError(f'不支持的模型线格式版本 {version}')
    symbol_count, offset = _take_u(blob, offset, 4, '符号数')
    symbols: list[int] = []
    classes: list[int] = []
    for _ in range(symbol_count):
        symbol, offset = _take_u(blob, offset, 4, '符号')
        color, offset = _take_u(blob, offset, 4, '颜色类')
        symbols.append(normalize_symbol(symbol))
        classes.append(color)
    code_count, offset = _take_u(blob, offset, 4, '码字数')
    codewords: list[str] = []
    for _ in range(code_count):
        length, offset = _take_u(blob, offset, 1, '码字长度')
        raw, offset = _take(blob, offset, length, '码字内容')
        try:
            code = raw.decode('ascii')
        except UnicodeDecodeError as exc:
            raise WireError(f'码字不是 ASCII: {exc}') from exc
        codewords.append(code)
    list_count, offset = _take_u(blob, offset, 4, '清单数')
    lists: list[tuple[int, ...]] = []
    for _ in range(list_count):
        size, offset = _take_u(blob, offset, 4, '清单长度')
        candidate: list[int] = []
        for _ in range(size):
            symbol, offset = _take_u(blob, offset, 4, '清单符号')
            candidate.append(normalize_symbol(symbol))
        lists.append(tuple(candidate))
    if offset != len(body):
        raise WireError('模型正文长度与声明字段不一致')
    try:
        return Model(symbols=tuple(symbols), class_of=tuple(classes),
                     codewords=tuple(codewords), lists=tuple(lists))
    except ValueError as exc:
        raise WireError(f'模型内容非法: {exc}') from exc


def pack_frame(name: str, symbol_count: int, payload: bytes, valid_bits: int) -> bytes:
    """序列化单帧，名字仅用于归档目录，帧体内部不保存。"""
    body = bytearray(FRAME_MAGIC)
    body += _u32(symbol_count)
    body += _u64(valid_bits)
    body += _u32(len(payload))
    body += payload
    return bytes(body) + _checksum(bytes(body))


def unpack_frame(blob: bytes) -> tuple[int, bytes, int]:
    """解析帧段，返回 ``(符号数, 负载字节, 有效位数)`` 并校验。"""
    if len(blob) < 4 + 4 + 8 + 4 + _CHECKSUM_SIZE:
        raise WireError('帧段长度不足')
    magic, _ = _take(blob, 0, 4, '帧魔术字')
    if magic != FRAME_MAGIC:
        raise WireError('帧魔术字不符')
    body, checksum = blob[:-_CHECKSUM_SIZE], blob[-_CHECKSUM_SIZE:]
    if _checksum(body) != checksum:
        raise WireError('帧校验和不匹配')
    offset = 4
    symbol_count, offset = _take_u(blob, offset, 4, '帧符号数')
    valid_bits, offset = _take_u(blob, offset, 8, '有效位数')
    payload_len, offset = _take_u(blob, offset, 4, '负载长度')
    payload, offset = _take(blob, offset, payload_len, '帧负载')
    if offset != len(body):
        raise WireError('帧正文长度与声明字段不一致')
    return symbol_count, payload, valid_bits


def pack_archive(model: Model, frames: list[tuple[str, int, bytes, int]]) -> bytes:
    """打包随附模型的多帧归档；``frames`` 项为 (名字, 符号数, 负载, 有效位)。"""
    model_blob = pack_model(model)
    head = bytearray(ARCHIVE_MAGIC)
    head += _u16(WIRE_VERSION)
    head += _u64(len(model_blob))
    directory_offset = len(head) + len(model_blob)
    names: list[bytes] = []
    for name, _, _, _ in frames:
        raw = name.encode('utf-8')
        if len(raw) > 0xFF:
            raise WireError(f'帧名过长: {name}')
        names.append(raw)
    directory_size = 4 + sum(1 + len(raw) + 8 + 8 for raw in names)
    frame_offset = directory_offset + directory_size
    directory = bytearray(_u32(len(frames)))
    frame_blobs = bytearray()
    cursor = frame_offset
    for (name, symbol_count, payload, valid_bits), raw in zip(frames, names):
        directory += len(raw).to_bytes(1, 'big') + raw
        directory += _u64(cursor)
        packed = pack_frame(name, symbol_count, payload, valid_bits)
        directory += _u64(len(packed))
        frame_blobs += packed
        cursor += len(packed)
    body = bytes(head) + model_blob + bytes(directory) + bytes(frame_blobs)
    return body + _checksum(body)


def unpack_archive(blob: bytes) -> tuple[Model, list['ArchiveEntry']]:
    """解析归档目录与模型，帧体保持懒加载，不随目录解析。"""
    if len(blob) < 4 + 2 + 8 + 4 + _CHECKSUM_SIZE:
        raise WireError('归档长度不足')
    if blob[:4] != ARCHIVE_MAGIC:
        raise WireError('归档魔术字不符')
    body, checksum = blob[:-_CHECKSUM_SIZE], blob[-_CHECKSUM_SIZE:]
    if _checksum(body) != checksum:
        raise WireError('归档校验和不匹配')
    offset = 4
    version, offset = _take_u(blob, offset, 2, '归档版本')
    if version != WIRE_VERSION:
        raise WireError(f'不支持的归档线格式版本 {version}')
    model_len, offset = _take_u(blob, offset, 8, '模型长度')
    model_blob, model_end = _take(blob, offset, model_len, '模型段')
    model = unpack_model(model_blob)
    frame_count, directory = _take_u(blob, model_end, 4, '帧数')
    entries: list[ArchiveEntry] = []
    cursor = directory
    for index in range(frame_count):
        name_len, cursor = _take_u(blob, cursor, 1, '帧名长度')
        raw, cursor = _take(blob, cursor, name_len, '帧名')
        try:
            name = raw.decode('utf-8')
        except UnicodeDecodeError as exc:
            raise WireError(f'帧名不是 UTF-8: {exc}') from exc
        frame_offset, cursor = _take_u(blob, cursor, 8, '帧偏移')
        frame_length, cursor = _take_u(blob, cursor, 8, '帧长度')
        end = frame_offset + frame_length
        if frame_offset < cursor or end > len(body):
            raise WireError(f'帧 {index} 声明范围超出归档实际字节区间')
        entries.append(ArchiveEntry(name=name, offset=frame_offset,
                                    length=frame_length))
    return model, entries


class ArchiveEntry:
    """归档目录中的单帧定位信息。"""

    __slots__ = ('name', 'offset', 'length')

    def __init__(self, name: str, offset: int, length: int) -> None:
        self.name = name
        self.offset = offset
        self.length = length

    def __repr__(self) -> str:
        return f'ArchiveEntry(name={self.name!r}, offset={self.offset}, length={self.length})'

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ArchiveEntry):
            return NotImplemented
        return (self.name == other.name and self.offset == other.offset
                and self.length == other.length)
