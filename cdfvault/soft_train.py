"""Convenience wrapper mirroring the hard codec's ``train`` entry point."""
from .soft_training import fit_soft_model


def train_soft(alphabet, records, *, pseudo=1.0, precision=4096,
               max_iterations=200, tolerance=1e-9):
    """Pool endpoint records and return the centrally fitted SoftModel."""
    _, model, _ = fit_soft_model(alphabet, records, pseudo=pseudo, precision=precision,
                                 max_iterations=max_iterations, tolerance=tolerance)
    return model
