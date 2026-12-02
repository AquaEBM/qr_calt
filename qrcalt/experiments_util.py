from . import config


def model_experiments(names=None) -> dict:
    """Experiments (kind: model) from config/experiments.yaml, optionally restricted to `names`."""
    ex = config.experiments()
    return {n: e for n, e in ex.items() if e["kind"] == "model" and (not names or n in names)}
