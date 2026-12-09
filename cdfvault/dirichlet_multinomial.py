"""Convenience module name for Dirichlet–multinomial model selection."""

from .dirichlet import (
    DirichletCandidate,
    ModelSelection,
    candidate_scores,
    dm_probability,
    dm_log_probability,
    dirichlet_multinomial_log_likelihood,
    exact_dm_probability,
    joint_log_likelihood,
    normalize_alpha,
    normalize_candidates,
    select_candidate,
    select_dirichlet_model,
    select_model,
)

DirichletMultinomialCandidate = DirichletCandidate
DirichletMultinomialModel = DirichletCandidate
DirichletMultinomialSelection = ModelSelection
DirichletMultinomialLikelihood = dirichlet_multinomial_log_likelihood
dm_select_candidate = select_dirichlet_model
dm_select_model = select_dirichlet_model
select_dirichlet_multinomial = select_dirichlet_model

__all__ = [
    'DirichletCandidate',
    'DirichletMultinomialCandidate',
    'DirichletMultinomialModel',
    'DirichletMultinomialSelection',
    'ModelSelection',
    'candidate_scores',
    'dm_probability',
    'dm_log_probability',
    'dirichlet_multinomial_log_likelihood',
    'DirichletMultinomialLikelihood',
    'exact_dm_probability',
    'joint_log_likelihood',
    'normalize_alpha',
    'normalize_candidates',
    'select_candidate',
    'select_dirichlet_model',
    'select_dirichlet_multinomial',
    'select_model',
    'dm_select_candidate',
    'dm_select_model',
]
