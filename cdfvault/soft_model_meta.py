"""Identity fingerprints shared by soft frames, models and archives."""
from hashlib import sha256
from .soft_model_wire import pack_soft_model


def model_digest(model):
    return sha256(pack_soft_model(model)).digest()
