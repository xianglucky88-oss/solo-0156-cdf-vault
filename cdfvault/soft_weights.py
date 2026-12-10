"""Canonical category-probability weight vectors for the soft mixture codec.

A context recognizer emits a full probability vector over categories instead of
a single hard category.  Weight vectors are never pre-registered: every frame
carries its own sequence, canonicalized once into fixed-point unsigned 16-bit
integers that sum to :data:`WEIGHT_TOTAL`.  Encoder and decoder derive
bit-identical integer mixture tables from these bytes, so floating point never
crosses the wire boundary.
"""
from struct import Struct
from math import isfinite
from .limits import MAX_CONTEXTS

WEIGHT_BITS = 16
WEIGHT_TOTAL = (1 << WEIGHT_BITS) - 1  # 65535 fixed-point units per position
_WEIGHT = Struct('>H')


def validate_vector(weights, count):
    """Return a normalized tuple of finite, non-negative float weights."""
    if type(count) is not int or not 1 <= count <= MAX_CONTEXTS:
        raise ValueError('category count outside model limits')
    vector = tuple(weights)
    if len(vector) != count:
        raise ValueError('weight vector must span every category')
    values = []
    for weight in vector:
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise ValueError('weights must be numeric')
        value = float(weight)
        if not isfinite(value) or value < 0.0:
            raise ValueError('weights must be finite and non-negative')
        values.append(value)
    total = sum(values)
    if total <= 0.0:
        raise ValueError('weight vector must have positive mass')
    return tuple(value / total for value in values)


def scale_vector(weights, count):
    """Largest-remainder scaling of a weight vector to WEIGHT_TOTAL units."""
    normalized = validate_vector(weights, count)
    raw = [weight * WEIGHT_TOTAL for weight in normalized]
    floors = [int(value) for value in raw]  # floor for non-negative values
    remainder = WEIGHT_TOTAL - sum(floors)
    if remainder < 0:
        raise ValueError('weight scaling overflow')
    order = sorted(range(count), key=lambda i: (-(raw[i] - floors[i]), i))
    for index in order[:remainder]:
        floors[index] += 1
    return tuple(floors)


def pack_weights(weight_vectors, count):
    """Canonicalize an iterable of float weight vectors into fixed bytes."""
    result = bytearray()
    seen = 0
    for vector in weight_vectors:
        if seen == (1 << 20):
            raise ValueError('frame weight stream exceeds the symbol limit')
        for unit in scale_vector(vector, count):
            result.extend(_WEIGHT.pack(unit))
        seen += 1
    return bytes(result)


def unpack_weights(data, count):
    """Parse packed weight bytes into per-position integer unit tuples."""
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise ValueError('packed weights must be bytes-like')
    data = bytes(data)
    stride = count * _WEIGHT.size
    if len(data) % stride:
        raise ValueError('weight stream length does not match category count')
    positions = len(data) // stride
    return tuple(tuple(_WEIGHT.unpack_from(data, (position * count + k) * _WEIGHT.size)[0]
                       for k in range(count)) for position in range(positions))


def canonical_weights(weights, count):
    """Accept either float vectors or pre-packed bytes; return packed bytes."""
    if isinstance(weights, (bytes, bytearray)):
        packed = bytes(weights)
        unpack_weights(packed, count)  # validates shape and width
        return packed
    if isinstance(weights, memoryview):
        return canonical_weights(bytes(weights), count)
    return pack_weights(weights, count)


def weight_stream_digest(weight_bytes, count):
    """Fingerprint of the canonical weight stream plus its category count."""
    from hashlib import sha256
    unpack_weights(weight_bytes, count)
    digest = sha256()
    digest.update(b'SWGT')
    digest.update(count.to_bytes(2, 'big'))
    digest.update(weight_bytes)
    return digest.digest()
