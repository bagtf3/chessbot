"""Model name -> model. Configs and checkpoints (`arch`) only ever hold the name.

DO NOT CREATE A PER-MODEL FILE UNTIL A WINNER IS PICKED. Only the production model
and the few models kept on purpose, like the tiny test one, get a file here.
Candidates for a bake-off or a speed test come from a temporary builder inside the
script that tests them, put together from helpers.py.
"""
from xerces.models import m137_4g10t_d256s, m137_8c8t_d256_ng, m137s_2g4t_d64

MODELS = {
    "m137_4g10t_d256s": m137_4g10t_d256s.M137,
    "m137s_2g4t_d64": m137s_2g4t_d64.build,
    "m13-7-8c8t-d256-ng": m137_8c8t_d256_ng.M137Xc0h,
}


def build_model(name, log_params=False):
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {sorted(MODELS)}")
    model = MODELS[name]()
    if log_params:
        print(f"  PT params: {sum(p.numel() for p in model.parameters()):,}")
    return model
