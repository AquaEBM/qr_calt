"""Internal: executes ONE queued job.  Workers start it as `python -m qrcalt.job --exp NAME [--no-test]`.
Exit codes: 0 ok, 3 experiment already running elsewhere."""
import argparse, sys

from . import experiment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--no-test", action="store_true")
    a = ap.parse_args()
    sys.exit(experiment.run(a.exp, tests=not a.no_test))


if __name__ == "__main__":
    main()
