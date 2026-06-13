import argparse

from .config import load_config
from .pipeline import run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="das-dvv",
                                     description="Compute dv/v from DAS data")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run", help="run the full pipeline from a YAML config")
    run_p.add_argument("--config", required=True, help="path to YAML config")
    args = parser.parse_args(argv)

    if args.command == "run":
        cfg = load_config(args.config)
        results = run(cfg)
        for method, rows in results.items():
            print(f"{method}: wrote {len(rows)} dv/v rows to "
                  f"{cfg.output_dir}/dvv_{method}.csv")
        return 0
    return 1
