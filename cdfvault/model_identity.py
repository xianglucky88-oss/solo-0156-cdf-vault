from hashlib import sha256
from .model_wire import pack_model


def model_digest(model):
    return sha256(pack_model(model)).digest()
