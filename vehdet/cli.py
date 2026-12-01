import argparse
import ast
import sys
from pathlib import Path

from .config import Config

ROOT_HINT = "run from the repository root"


def base_parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", help="JSON config to start from (default: built-in defaults)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="override config fields, e.g. --set iters=3000 batch=8 device=cpu")
    p.add_argument("--smoke", action="store_true",
                   help="tiny run to check the pipeline end to end (few iterations, small crops)")
    return p


def resolve_config(args) -> Config:
    cfg = Config.from_json(args.config) if args.config else Config()
    if args.smoke:
        cfg.iters, cfg.eval_every, cfg.batch, cfg.crop, cfg.warmup = 200, 100, 4, 256, 20
    for kv in args.set:
        k, v = kv.split("=", 1)
        if not hasattr(cfg, k):
            sys.exit(f"unknown config key: {k}")
        old = getattr(cfg, k)
        try:
            val = ast.literal_eval(v)
        except Exception:
            val = v
        if isinstance(old, bool) and isinstance(val, str):
            val = val.lower() in ("1", "true", "yes")
        setattr(cfg, k, val)
    if not Path(cfg.data_root).exists():
        sys.exit(f"data_root {cfg.data_root} not found ({ROOT_HINT})")
    return cfg
