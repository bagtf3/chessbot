"""m137s_2g4t_d64, a tiny M137 for trainer test runs."""
from xerces.models.m137_4g10t_d256s import M137


def build():
    return M137(width=64, policy_width=128, heads=4, ff=256, n_convs=2, n_blocks=4)
