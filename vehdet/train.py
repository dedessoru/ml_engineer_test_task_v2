"""Shared training loop and helpers."""
from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .config import Config, is_forbidden
from .data import CropSampler, load_clips, list_clips, worker_init
from .decode import predict_image
from .losses import total_loss
from .metrics import ap_table, match_frame, summarize
from .model import build_model


def pick_device(cfg: Config) -> torch.device:
    if cfg.device != "auto":
        return torch.device(cfg.device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def train_clips(cfg: Config) -> list[str]:
    root = Path(cfg.data_root)
    clips = list_clips(root)
    skipped = [c for c in clips if is_forbidden(c, cfg)]
    if skipped:
        print(f"Skipping test clips found in {root}: {skipped}")
    clips = [c for c in clips if not is_forbidden(c, cfg)]
    if len(clips) < 2:
        raise SystemExit(f"need >= 2 training clips, found {clips}")
    return clips


def lr_at(it, cfg):
    if it < cfg.warmup:
        return cfg.lr * (it + 1) / cfg.warmup
    p = (it - cfg.warmup) / max(1, cfg.iters - cfg.warmup)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * min(1.0, p)))


def predict_frames(model, frames, cfg, device):
    return [predict_image(model, fr.img, cfg, device) for fr in frames]


def match_frames(frames, preds, cfg, **kw):
    return [match_frame(fr.boxes, p, cfg, clip=fr.clip, time_sec=fr.time_sec, **kw)
            for fr, p in zip(frames, preds)]


def evaluate_frames(model, frames, cfg, device, thr=0.3):
    preds = predict_frames(model, frames, cfg, device)
    m = match_frames(frames, preds, cfg)
    return {"ap": ap_table(m, cfg), "at_thr": summarize(m, cfg, thr, cfg.train_fps), "thr": thr}


def run_training(cfg: Config, clips: list[str], out_dir: Path, val_clips: list[str] | None = None,
                 log_name="log.jsonl"):
    """Train from scratch on `clips`. If val_clips is given, evaluate and checkpoint every
    cfg.eval_every iterations. Always saves the LAST checkpoint as last.pt."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(cfg.to_json())
    seed_all(cfg.seed)
    device = pick_device(cfg)
    tr_frames, st = load_clips(cfg.data_root, clips, cfg)
    va_frames = load_clips(cfg.data_root, val_clips, cfg)[0] if val_clips else []
    ds = CropSampler(tr_frames, cfg, seed=cfg.seed)
    info = {"train_clips": clips, "val_clips": val_clips or [], "device": str(device),
            "load_stats": st.__dict__, "far_band_source_boxes": ds.far_sources,
            "copy_paste_patches": len(ds.patches)}
    print(json.dumps(info))
    if ds.far_sources < 30:
        print(f"WARNING: only {ds.far_sources} distinct 200-400 m boxes in training clips {clips}; "
              "far-band crops are sampled with heavy repetition.")
    dl = torch.utils.data.DataLoader(ds, batch_size=cfg.batch, num_workers=cfg.num_workers,
                                     worker_init_fn=worker_init if cfg.num_workers else None,
                                     persistent_workers=cfg.num_workers > 0)
    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    log = open(out_dir / log_name, "w")
    log.write(json.dumps({"info": info}) + "\n")
    history = []
    t0 = time.time()
    it = 0
    run = {"hm": 0.0, "wh": 0.0, "off": 0.0, "n": 0}
    for batch in dl:
        if it >= cfg.iters:
            break
        model.train()
        for g in opt.param_groups:
            g["lr"] = lr_at(it, cfg)
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch["img"])
        loss, parts = total_loss(out, batch, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        it += 1
        for k in ("hm", "wh", "off"):
            run[k] += parts[k]
        run["n"] += 1
        if it % 50 == 0 or it == cfg.iters:
            n = run["n"]
            rec = {"iter": it, "lr": lr_at(it - 1, cfg), "time_s": round(time.time() - t0, 1),
                   **{k: run[k] / n for k in ("hm", "wh", "off")}}
            print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
            run = {"hm": 0.0, "wh": 0.0, "off": 0.0, "n": 0}
        if va_frames and (it % cfg.eval_every == 0 or it == cfg.iters):
            ev = evaluate_frames(model, va_frames, cfg, device)
            rec = {"iter": it, "val_ap": ev["ap"],
                   "val_at_0.3": {k: v for k, v in ev["at_thr"].items() if not k.startswith("_")}}
            print(json.dumps({"iter": it, "val_ap": ev["ap"]}))
            log.write(json.dumps(rec) + "\n"); log.flush()
            history.append(rec)
            torch.save({"model": model.state_dict(), "iter": it}, out_dir / f"iter_{it:06d}.pt")
    torch.save({"model": model.state_dict(), "iter": it}, out_dir / "last.pt")
    log.close()
    return model, history


def load_model(cfg: Config, ckpt: Path, device):
    c = Config(**{**cfg.__dict__, "pretrained": False})
    model = build_model(c).to(device)
    sd = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(sd["model"])
    model.eval()
    return model


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
