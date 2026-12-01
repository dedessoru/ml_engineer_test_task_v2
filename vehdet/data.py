"""Loading of data/prepared, cleanup, band-balanced crop sampling and CenterNet targets."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import Config, is_forbidden

MAX_OBJS = 384


@dataclass
class Frame:
    clip: str
    name: str
    img: np.ndarray            # HxWx3 uint8 RGB, already resized to cfg.target_width
    boxes: np.ndarray          # Nx4 float32 x1,y1,x2,y2 in px of the resized image
    time_sec: float | None
    scale: float               # resized / original
    orig_wh: tuple


@dataclass
class LoadStats:
    frames: int = 0
    boxes_in: int = 0
    duplicates_dropped: int = 0
    boxes_clipped: int = 0
    degenerate_dropped: int = 0
    boxes_out: int = 0

    def add(self, o: "LoadStats"):
        for k in self.__dataclass_fields__:
            setattr(self, k, getattr(self, k) + getattr(o, k))


# --------------------------------------------------------------------------- files

def read_manifest(root: Path) -> list[dict]:
    path = root / "manifest.csv"
    if path.exists():
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    rows = []  # fallback: scan images/<clip>/*.png
    for clip_dir in sorted((root / "images").iterdir()):
        if clip_dir.is_dir():
            for p in sorted(clip_dir.glob("*.png")):
                rows.append({"clip": clip_dir.name, "frame_file": p.name})
    return rows


def list_clips(root: Path) -> list[str]:
    seen = []
    for r in read_manifest(root):
        if r["clip"] not in seen:
            seen.append(r["clip"])
    return seen


def _resolve_image(root: Path, clip: str, frame_file: str) -> Path:
    for cand in (root / frame_file, root / "images" / clip / frame_file,
                 root / "images" / clip / Path(frame_file).name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"image for {clip}/{frame_file} not found under {root}")


def read_yolo(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def load_clip(root: Path, clip: str, cfg: Config) -> tuple[list[Frame], LoadStats]:
    if is_forbidden(clip, cfg):
        raise PermissionError(f"refusing to load test clip '{clip}' in a training code path")
    st = LoadStats()
    frames = []
    rows = [r for r in read_manifest(root) if r["clip"] == clip]
    if not rows:
        raise ValueError(f"clip {clip} not in manifest")
    for r in rows:
        ip = _resolve_image(root, clip, r["frame_file"])
        img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"cannot read {ip} (Git LFS pointer?)")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H0, W0 = img.shape[:2]
        s = cfg.target_width / W0
        if s != 1.0:
            img = cv2.resize(img, (cfg.target_width, round(H0 * s)), interpolation=cv2.INTER_AREA)
        H, W = img.shape[:2]
        lines = read_yolo(root / "labels" / clip / (ip.stem + ".txt"))
        st.frames += 1
        st.boxes_in += len(lines)
        if cfg.drop_exact_duplicates:
            uniq = list(dict.fromkeys(lines))
            st.duplicates_dropped += len(lines) - len(uniq)
            lines = uniq
        bx = []
        for ln in lines:
            v = ln.split()
            cx, cy, w, h = (float(x) for x in v[1:5])
            x1, y1, x2, y2 = (cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H
            if cfg.clip_boxes_to_image:
                c = (max(0, x1), max(0, y1), min(W, x2), min(H, y2))
                if c != (x1, y1, x2, y2):
                    st.boxes_clipped += 1
                x1, y1, x2, y2 = c
            if x2 - x1 < 1 or y2 - y1 < 1:
                st.degenerate_dropped += 1
                continue
            bx.append((x1, y1, x2, y2))
        boxes = np.array(bx, np.float32).reshape(-1, 4)
        st.boxes_out += len(boxes)
        t = r.get("time_sec")
        frames.append(Frame(clip, ip.stem, img, boxes,
                            float(t) if t not in (None, "") else None, s, (W0, H0)))
    return frames, st


def load_clips(root, clips, cfg):
    root = Path(root)
    out, total = [], LoadStats()
    for c in clips:
        fr, st = load_clip(root, c, cfg)
        out += fr
        total.add(st)
    return out, total


def box_band(cfg: Config, boxes: np.ndarray) -> np.ndarray:
    """-1 = below min size (ignored), 0..len(bands)-1, len(bands) = beyond last band."""
    w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
    size = np.sqrt(np.maximum(w * h, 1e-6))
    d = cfg.distance_m(w, h)
    band = np.full(len(boxes), len(cfg.bands), np.int64)
    for i, (lo, hi) in enumerate(cfg.bands):
        band[(d >= lo) & (d < hi)] = i
    band[size < cfg.min_box_px] = -1
    return band


# --------------------------------------------------------------------------- targets

def draw_gaussian(hm, cx, cy, sx, sy):
    H, W = hm.shape
    rx, ry = int(math.ceil(3 * sx)), int(math.ceil(3 * sy))
    x0, x1 = max(0, int(cx) - rx), min(W, int(cx) + rx + 1)
    y0, y1 = max(0, int(cy) - ry), min(H, int(cy) + ry + 1)
    if x0 >= x1 or y0 >= y1:
        return
    xs = np.arange(x0, x1) - int(cx)
    ys = np.arange(y0, y1) - int(cy)
    g = np.exp(-(xs[None, :] ** 2) / (2 * sx * sx) - (ys[:, None] ** 2) / (2 * sy * sy))
    np.maximum(hm[y0:y1, x0:x1], g, out=hm[y0:y1, x0:x1])


def make_targets(boxes, ignore_boxes, size_hw, cfg: Config):
    s = cfg.stride
    Ho, Wo = size_hw[0] // s, size_hw[1] // s
    hm = np.zeros((Ho, Wo), np.float32)
    ign = np.zeros((Ho, Wo), np.float32)
    ind = np.zeros(MAX_OBJS, np.int64)
    mask = np.zeros(MAX_OBJS, np.float32)
    wh = np.zeros((MAX_OBJS, 2), np.float32)
    off = np.zeros((MAX_OBJS, 2), np.float32)
    for b in ignore_boxes:
        x0, y0 = max(0, int(b[0] / s) - 1), max(0, int(b[1] / s) - 1)
        x1, y1 = min(Wo, int(math.ceil(b[2] / s)) + 1), min(Ho, int(math.ceil(b[3] / s)) + 1)
        ign[y0:y1, x0:x1] = 1.0
    k = 0
    order = np.argsort(-(boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])) if len(boxes) else []
    for i in order:  # large first, small drawn last so their peaks survive
        x1, y1, x2, y2 = boxes[i]
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2 / s, (y1 + y2) / 2 / s
        ci, cj = int(cx), int(cy)
        if not (0 <= ci < Wo and 0 <= cj < Ho):
            continue
        sx = max(cfg.min_sigma, cfg.gauss_alpha * w / s / 6)
        sy = max(cfg.min_sigma, cfg.gauss_alpha * h / s / 6)
        draw_gaussian(hm, cx, cy, sx, sy)
        hm[cj, ci] = 1.0
        ign[cj, ci] = 0.0
        if k < MAX_OBJS:
            ind[k] = cj * Wo + ci
            mask[k] = 1.0
            wh[k] = (math.log(max(w, 1.0) / s), math.log(max(h, 1.0) / s))
            off[k] = (cx - ci, cy - cj)
            k += 1
    ign[hm >= 1.0] = 0.0
    return dict(hm=hm[None], ign=ign[None], ind=ind, mask=mask, wh=wh, off=off)


# --------------------------------------------------------------------------- sampler

class CropSampler(torch.utils.data.Dataset):
    """Infinite stream of augmented crops. Index is ignored; randomness from a per-worker RNG."""

    def __init__(self, frames: list[Frame], cfg: Config, length: int = 10**9, seed: int = 0):
        self.frames, self.cfg, self.length = frames, cfg, length
        self.rng = np.random.default_rng(seed)
        self.far, self.anyb, self.patches = [], [], []
        far_band = 1  # index of 200-400 in cfg.bands
        for fi, fr in enumerate(frames):
            bands = box_band(cfg, fr.boxes)
            for bi, b in enumerate(fr.boxes):
                self.anyb.append((fi, bi))
                if bands[bi] == far_band:
                    self.far.append((fi, bi))
                if cfg.copy_paste and bands[bi] >= 0:
                    x1, y1, x2, y2 = b.astype(int)
                    m = 2
                    p = fr.img[max(0, y1 - m):y2 + m, max(0, x1 - m):x2 + m]
                    if p.size and p.shape[0] >= 4 and p.shape[1] >= 4:
                        self.patches.append(p.copy())
        self.far_sources = len(self.far)

    def __len__(self):
        return self.length

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)

    def _pick(self):
        r, cfg = self.rng.random(), self.cfg
        if r < cfg.p_center_far and self.far:
            fi, bi = self.far[self.rng.integers(len(self.far))]
        elif r < cfg.p_center_far + cfg.p_center_any and self.anyb:
            fi, bi = self.anyb[self.rng.integers(len(self.anyb))]
        else:
            fi = self.rng.integers(len(self.frames))
            fr = self.frames[fi]
            return fr, (self.rng.uniform(0, fr.img.shape[1]), self.rng.uniform(0, fr.img.shape[0]))
        fr = self.frames[fi]
        b = fr.boxes[bi]
        return fr, ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)

    def __getitem__(self, _):
        cfg, rng = self.cfg, self.rng
        fr, (cx, cy) = self._pick()
        s = rng.uniform(*cfg.scale_range)
        win = cfg.crop / s
        jitter = win * 0.35
        cx += rng.uniform(-jitter, jitter)
        cy += rng.uniform(-jitter, jitter)
        H, W = fr.img.shape[:2]
        x0 = float(np.clip(cx - win / 2, -win * 0.1, max(W - win * 0.9, 0)))
        y0 = float(np.clip(cy - win / 2, -win * 0.1, max(H - win * 0.9, 0)))
        M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
        interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
        img = cv2.warpAffine(fr.img, M, (cfg.crop, cfg.crop), flags=interp,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
        boxes = (fr.boxes - np.array([x0, y0, x0, y0], np.float32)) * s
        c = cfg.crop
        ctr = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1) \
            if len(boxes) else np.zeros((0, 2))
        keep = (ctr[:, 0] >= 0) & (ctr[:, 0] < c) & (ctr[:, 1] >= 0) & (ctr[:, 1] < c)
        boxes = np.clip(boxes[keep], 0, c)

        if cfg.copy_paste and self.patches and rng.random() < cfg.p_copy_paste:
            img, boxes = self._paste(img, boxes, s)

        if cfg.hflip and rng.random() < 0.5:
            img = img[:, ::-1].copy()
            boxes = boxes.copy()
            boxes[:, [0, 2]] = c - boxes[:, [2, 0]]
        img = self._photometric(img)

        size = np.sqrt(np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 0)) \
            if len(boxes) else np.zeros(0)
        small = size < cfg.min_box_px
        t = make_targets(boxes[~small], boxes[small], (c, c), cfg)
        t = {k: torch.from_numpy(v) for k, v in t.items()}
        t["img"] = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return t

    def _paste(self, img, boxes, s):
        rng, c = self.rng, self.cfg.crop
        out = img.copy()
        boxes = list(boxes)
        for _ in range(rng.integers(1, self.cfg.copy_paste_max + 1)):
            p = self.patches[rng.integers(len(self.patches))]
            ps = s * rng.uniform(0.8, 1.2)
            ph, pw = max(4, round(p.shape[0] * ps)), max(4, round(p.shape[1] * ps))
            if ph >= c // 2 or pw >= c // 2:
                continue
            q = cv2.resize(p, (pw, ph), interpolation=cv2.INTER_AREA if ps < 1 else cv2.INTER_LINEAR)
            if rng.random() < 0.5:
                q = q[:, ::-1]
            for _try in range(10):
                x, y = int(rng.integers(0, c - pw)), int(rng.integers(0, c - ph))
                nb = np.array([x + 2 * ps, y + 2 * ps, x + pw - 2 * ps, y + ph - 2 * ps], np.float32)
                if all(nb[2] < b[0] - 2 or nb[0] > b[2] + 2 or nb[3] < b[1] - 2 or nb[1] > b[3] + 2
                       for b in boxes):
                    out[y:y + ph, x:x + pw] = q
                    boxes.append(nb)
                    break
        return out, np.array(boxes, np.float32).reshape(-1, 4)

    def _photometric(self, img):
        cfg, rng = self.cfg, self.rng
        img = img.astype(np.float32)
        if cfg.color_jitter:
            img = img * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)          # contrast, brightness
            gray = img.mean(2, keepdims=True)
            img = gray + (img - gray) * rng.uniform(0.6, 1.4)                  # saturation
        if rng.random() < cfg.p_blur:
            k = int(rng.choice([3, 5]))
            img = cv2.GaussianBlur(img, (k, k), 0)
        if rng.random() < cfg.p_noise:
            img = img + rng.normal(0, rng.uniform(2, 8), img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)


def worker_init(wid):
    info = torch.utils.data.get_worker_info()
    info.dataset.reseed(info.seed % (2**32))


# --------------------------------------------------------------------------- inference input

def to_input(img: np.ndarray, multiple: int = 32):
    """HxWx3 uint8 RGB -> 1x3xH'xW' float tensor padded to a multiple of 32."""
    H, W = img.shape[:2]
    Hp, Wp = math.ceil(H / multiple) * multiple, math.ceil(W / multiple) * multiple
    pad = np.full((Hp, Wp, 3), 114, np.uint8)
    pad[:H, :W] = img
    return torch.from_numpy(pad).permute(2, 0, 1).float().div(255.0)[None]
