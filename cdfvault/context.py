from hashlib import sha256
from struct import pack
from .limits import MAX_CONTEXTS, MAX_SYMBOLS


def context_ids(contexts, count):
    result = []
    for context in contexts:
        if len(result) == MAX_SYMBOLS or type(context) is not int or not 0 <= context < count <= MAX_CONTEXTS:
            raise ValueError('context sequence outside model or frame limits')
        result.append(context)
    return tuple(result)


def context_digest(contexts):
    digest = sha256()
    for context in contexts:
        digest.update(pack('>H', context))
    return digest.digest()
