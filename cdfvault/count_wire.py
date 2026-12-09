"""Binary wire format for Dirichlet–multinomial count archives.

Layout::

    header | candidate block | directory block (with CRC) | payloads

Each directory entry contains the group key, declared total, payload bit count,
absolute payload offset, byte length and payload CRC32.  Payloads are
concatenated in directory order, allowing any one group to be read without
decoding the others.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Sequence

from .dirichlet import DirichletCandidate

MAGIC = b'DMC1'
VERSION = 1
HEADER = struct.Struct('>4sBBIHHIII')
DIRECTORY_CRC = struct.Struct('>I')
ENTRY_FIXED = struct.Struct('>QQQII')
U8 = struct.Struct('>B')
U16 = struct.Struct('>H')
U32 = struct.Struct('>I')
U64 = struct.Struct('>Q')
F64 = struct.Struct('>d')

MAX_KEY_BYTES = 1 << 20


class WireReader:
    def __init__(self, data: bytes):
        self.data = data
        self.position = 0

    def take(self, length: int) -> bytes:
        if type(length) is not int or length < 0 or self.position + length > len(self.data):
            raise ValueError('count archive wire field is truncated')
        value = self.data[self.position:self.position + length]
        self.position += length
        return value

    def unpack(self, fmt: struct.Struct):
        return fmt.unpack(self.take(fmt.size))

    def u8(self) -> int:
        return self.unpack(U8)[0]

    def u16(self) -> int:
        return self.unpack(U16)[0]

    def u32(self) -> int:
        return self.unpack(U32)[0]

    def u64(self) -> int:
        return self.unpack(U64)[0]


def pack_number(value: Any) -> bytes:
    if type(value) is int:
        length = max(1, (value.bit_length() + 8) // 8)
        try:
            raw = value.to_bytes(length, 'big', signed=True)
        except OverflowError as exc:
            raise ValueError('integer candidate parameter is too large') from exc
        return b'i' + U16.pack(len(raw)) + raw
    if isinstance(value, float):
        return b'f' + F64.pack(value)
    if isinstance(value, Fraction):
        text = f'{value.numerator}/{value.denominator}'.encode('ascii')
        return b'r' + U32.pack(len(text)) + text
    from decimal import Decimal

    if isinstance(value, Decimal):
        text = str(value).encode('ascii')
        return b'd' + U32.pack(len(text)) + text
    raise ValueError('unsupported Dirichlet parameter type')


def unpack_number(reader: WireReader) -> Any:
    tag = reader.take(1)
    if tag == b'i':
        length = reader.u16()
        return int.from_bytes(reader.take(length), 'big', signed=True)
    if tag == b'f':
        return reader.unpack(F64)[0]
    if tag == b'r':
        length = reader.u32()
        text = reader.take(length).decode('ascii')
        numerator, denominator = text.split('/')
        return Fraction(int(numerator), int(denominator))
    if tag == b'd':
        from decimal import Decimal

        length = reader.u32()
        return Decimal(reader.take(length).decode('ascii'))
    raise ValueError('invalid candidate parameter tag')


def pack_key(key: Any) -> bytes:
    if key is None:
        return b'\x00'
    if type(key) is int:
        return b'\x01' + pack_number(key)
    if isinstance(key, str):
        raw = key.encode('utf-8')
        if len(raw) > MAX_KEY_BYTES:
            raise ValueError('group key is too long')
        return b'\x02' + U32.pack(len(raw)) + raw
    if isinstance(key, (bytes, bytearray)):
        raw = bytes(key)
        if len(raw) > MAX_KEY_BYTES:
            raise ValueError('group key is too long')
        return b'\x03' + U32.pack(len(raw)) + raw
    if isinstance(key, tuple):
        parts = b''.join(pack_key(item) for item in key)
        return b'\x04' + U16.pack(len(key)) + parts
    raise ValueError('group id must be None, int, str, bytes or tuple')


def unpack_key(reader: WireReader) -> Any:
    tag = reader.take(1)
    if tag == b'\x00':
        return None
    if tag == b'\x01':
        return unpack_number(reader)
    if tag == b'\x02':
        length = reader.u32()
        return reader.take(length).decode('utf-8')
    if tag == b'\x03':
        length = reader.u32()
        return reader.take(length)
    if tag == b'\x04':
        count = reader.u16()
        return tuple(unpack_key(reader) for _ in range(count))
    raise ValueError('invalid group key tag')


def pack_candidates(candidates: Sequence[DirichletCandidate]) -> bytes:
    out = bytearray(U16.pack(len(candidates)))
    for candidate in candidates:
        out.extend(U32.pack(len(candidate.alpha)))
        for alpha in candidate.alpha:
            out.extend(pack_number(alpha))
        if candidate.name is None:
            out.append(0)
        else:
            raw_name = candidate.name.encode('utf-8')
            out.append(1)
            out.extend(U32.pack(len(raw_name)))
            out.extend(raw_name)
    return bytes(out)


def unpack_candidates(blob: bytes, alphabet_size: int) -> tuple[DirichletCandidate, ...]:
    reader = WireReader(blob)
    count = reader.u16()
    if count == 0:
        raise ValueError('archive has no candidates')
    candidates = []
    for _ in range(count):
        alpha_length = reader.u32()
        if alpha_length != alphabet_size:
            raise ValueError('candidate alpha length differs from archive alphabet')
        alpha = tuple(unpack_number(reader) for _ in range(alpha_length))
        has_name = reader.u8()
        name = None
        if has_name == 1:
            name_length = reader.u32()
            name = reader.take(name_length).decode('utf-8')
        elif has_name != 0:
            raise ValueError('invalid candidate name flag')
        candidates.append(DirichletCandidate(alpha, name))
    if reader.position != len(blob):
        raise ValueError('candidate block has trailing bytes')
    return tuple(candidates)


@dataclass(frozen=True, slots=True)
class CountGroupEntry:
    index: int
    group_id: Any
    total: int
    bits: int
    offset: int
    payload_length: int
    crc32: int

    @property
    def end(self) -> int:
        return self.offset + self.payload_length


def build_directory(entries: Sequence[CountGroupEntry]) -> bytes:
    body = bytearray()
    for entry in entries:
        body.extend(ENTRY_FIXED.pack(
            entry.total,
            entry.bits,
            entry.offset,
            entry.payload_length,
            entry.crc32,
        ))
        key_blob = pack_key(entry.group_id)
        body.extend(U32.pack(len(key_blob)))
        body.extend(key_blob)
    checksum = zlib.crc32(bytes(body)) & 0xFFFFFFFF
    return bytes(body) + DIRECTORY_CRC.pack(checksum)


def parse_directory(blob: bytes, payload_start: int) -> tuple[tuple[CountGroupEntry, ...], int]:
    if len(blob) < DIRECTORY_CRC.size:
        raise ValueError('truncated count directory')
    body = blob[:-DIRECTORY_CRC.size]
    expected_checksum = DIRECTORY_CRC.unpack_from(blob, len(body))[0]
    if (zlib.crc32(body) & 0xFFFFFFFF) != expected_checksum:
        raise ValueError('count directory checksum mismatch')

    reader = WireReader(body)
    entries = []
    expected_offset = payload_start
    while reader.position < len(body):
        total, bits, offset, payload_length, checksum = reader.unpack(ENTRY_FIXED)
        key_length = reader.u32()
        group_id = unpack_key(WireReader(reader.take(key_length)))
        if type(total) is not int or total < 0:
            raise ValueError('invalid group total in directory')
        if type(bits) is not int or bits < 1:
            raise ValueError('invalid payload bit count in directory')
        if payload_length != (bits + 7) // 8:
            raise ValueError('payload byte length does not match valid bits')
        if offset != expected_offset:
            raise ValueError('count payloads are not contiguous in directory order')
        if payload_length > 0 and offset + payload_length > (1 << 63):
            raise ValueError('payload offset out of range')
        entries.append(CountGroupEntry(
            index=len(entries),
            group_id=group_id,
            total=total,
            bits=bits,
            offset=offset,
            payload_length=payload_length,
            crc32=checksum,
        ))
        expected_offset += payload_length

    if not entries:
        raise ValueError('count archive has no groups')
    return tuple(entries), expected_offset


def pack_header(
    alphabet_size: int,
    candidate_count: int,
    selected_index: int,
    group_count: int,
    candidate_length: int,
    directory_length: int,
) -> bytes:
    return HEADER.pack(
        MAGIC,
        VERSION,
        0,
        alphabet_size,
        candidate_count,
        selected_index,
        group_count,
        candidate_length,
        directory_length,
    )


def parse_header(data: bytes):
    if len(data) < HEADER.size:
        raise ValueError('truncated count archive header')
    (magic, version, flags, alphabet_size, candidate_count, selected_index,
     group_count, candidate_length, directory_length) = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError('invalid count archive magic')
    if version != VERSION or flags != 0:
        raise ValueError('unsupported count archive version')
    if not 1 <= alphabet_size <= 1 << 20:
        raise ValueError('count archive alphabet size out of range')
    if not 1 <= candidate_count <= 0xFFFF:
        raise ValueError('count archive candidate count out of range')
    if selected_index >= candidate_count:
        raise ValueError('selected candidate index outside candidates')
    if not 1 <= group_count <= 0xFFFFFFFF:
        raise ValueError('count archive group count out of range')
    if candidate_length <= 0 or directory_length < DIRECTORY_CRC.size:
        raise ValueError('count archive block lengths are invalid')
    return {
        'alphabet_size': alphabet_size,
        'candidate_count': candidate_count,
        'selected_index': selected_index,
        'group_count': group_count,
        'candidate_length': candidate_length,
        'directory_length': directory_length,
        'header_size': HEADER.size,
    }
