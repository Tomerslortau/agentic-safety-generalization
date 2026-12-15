"""Shared numerics for the linear-quadratic experiments.

Both sub-experiments (Lipschitz-ratio estimation and MLP imitation) compute the
same maps K_lqr(Q) and K_hinf(Q); this package holds the single implementation.
"""

from .solvers import (
    solve_lqr,
    solve_dgare,
    find_min_gamma_for_Q,
    find_hinf_gain,
    compute_K_hinf,
    sym,
    is_posdef,
    worst_case_cost,
    PAPER_HINF_SEARCH,
)
from .systems import (
    make_random_matrix,
    make_random_psd,
    sample_Qs_general,
    sample_psd_unitfro_min_eig_concentrated,
    scale_to_spectral_norm,
)

__all__ = [
    "solve_lqr", "solve_dgare", "find_min_gamma_for_Q", "find_hinf_gain",
    "compute_K_hinf", "sym", "is_posdef", "worst_case_cost", "PAPER_HINF_SEARCH",
    "make_random_matrix", "make_random_psd", "sample_Qs_general",
    "sample_psd_unitfro_min_eig_concentrated", "scale_to_spectral_norm",
]
