"""Train the final model once on ALL train clips with the iteration count chosen by
train_cv.py, keep the LAST checkpoint, and freeze it before any test clip is touched.

Outputs runs/final/: model.pt, config.json, thresholds.json, meta.json, FROZEN, log.jsonl

Usage: python scripts/train/train_final.py [--cv runs/cv]
"""
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vehdet.cli import base_parser, resolve_config  # noqa: E402
from vehdet.config import Config  # noqa: E402
from vehdet.model import build_model, check_budget  # noqa: E402
from vehdet.train import git_hash, run_training, sha256_file, train_clips  # noqa: E402


def main():
    p = base_parser(__doc__)
    p.add_argument("--cv", default="runs/cv")
    p.add_argument("--out", default="runs/final")
    args = p.parse_args()
    cv = Path(args.cv)
    if not args.config:
        folds = sorted(cv.glob("fold_*/config.json"))
        if folds:
            args.config = str(folds[0])           # same hyper-parameters as the CV runs
    cfg = resolve_config(args)
    summary = json.loads((cv / "cv_summary.json").read_text())
    cfg.iters = int(summary["chosen_iter"])
    out = Path(args.out)
    if (out / "FROZEN").exists():
        sys.exit(f"{out} is frozen; refusing to overwrite. Move it away to retrain.")
    n = check_budget(build_model(Config(**{**cfg.__dict__, "pretrained": False})), cfg)
    clips = train_clips(cfg)
    print(f"final training on {clips} for {cfg.iters} iterations (from {cv/'cv_summary.json'})")
    run_training(cfg, clips, out, val_clips=None)
    (out / "last.pt").rename(out / "model.pt")
    shutil.copy(cv / "thresholds.json", out / "thresholds.json")
    manifest = Path(cfg.data_root) / "manifest.csv"
    meta = {"n_params": n, "iters": cfg.iters, "seed": cfg.seed, "train_clips": clips,
            "git_commit": git_hash(), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "manifest_sha256": sha256_file(manifest) if manifest.exists() else None,
            "model_sha256": sha256_file(out / "model.pt"),
            "checkpoint_rule": "last iteration, no checkpoint selection"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "FROZEN").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    print("\nFrozen. Commit and tag BEFORE running on eval clips:\n"
          f"  git add {out}/config.json {out}/thresholds.json {out}/meta.json scripts vehdet\n"
          "  git commit -m 'Freeze final model before eval'\n"
          "  git tag pre-eval-freeze")


if __name__ == "__main__":
    main()
