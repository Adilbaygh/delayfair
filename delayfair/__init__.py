"""delayfair: delay-aware guaranteed satisfaction level in lossy capacitated canal trees
(computational project for paper 1a, Theorems 1* and 2*)."""
from .network import Network
from .theorem1 import (rank_f, phi_T, kappa, solve_lp, lambda_star, cut_bruteforce,
                       dinkelbach_mincut, leximin, all_subsets, layers)
from .theorem2 import (bounds, per_edge_bounds, price_of_delay_bounds, kappa_bar,
                       static_tight_edges, asymptotic_threshold, full_satisfaction_bracket)
from .simulate import simulate
from . import generators

__version__ = "1.2.6"
