"""All assumptions and hyper-parameters in one place.

Every run saves a copy of the resolved config next to its outputs, so the
README can quote exact values.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass


@dataclass
class Config:
    # ---------------- data ----------------
    data_root: str = "data/prepared"
    # Clips whose name matches any of these (case-insensitive substrings) are
    # TEST clips and are refused by every training / validation code path.
    forbidden_clip_patterns: tuple = ("eval", "add")
    target_width: int = 1920          # every frame resized to this width (ADD is 1920x1080)
    train_fps: float = 1.0            # hand labels of A-D were sampled at 1 fps
    drop_exact_duplicates: bool = True
    clip_boxes_to_image: bool = True

    # ---------------- distance model ----------------
    hfov_deg: float = 84.0
    l_real_m: float = 2.85            # sqrt(4.5 m * 1.8 m), orientation independent
    bands: tuple = ((0.0, 200.0), (200.0, 400.0))
    band_names: tuple = ("0-200", "200-400")

    # Objects below this size (geometric mean side, px at target_width) were not
    # labelled on purpose (traffic lights, poles, glare look identical at 5 px).
    # GT below it is ignored (neither TP nor FN) and predictions below it are
    # dropped before matching. 6 px ~ 500 m, i.e. outside both reported bands.
    min_box_px: float = 6.0

    # ---------------- sampling / augmentation ----------------
    crop: int = 512
    scale_range: tuple = (0.6, 1.5)
    p_center_far: float = 0.5         # crop centred on a 200-400 m box
    p_center_any: float = 0.3         # crop centred on any box; rest uniform
    hflip: bool = True
    color_jitter: bool = True
    p_blur: float = 0.2
    p_noise: float = 0.2
    copy_paste: bool = True
    p_copy_paste: float = 0.5
    copy_paste_max: int = 4

    # ---------------- model ----------------
    backbone: str = "mobilenetv3_small_050"
    pretrained: bool = True           # ImageNet weights from timm (allowed by rule 3)
    out_indices: tuple = (1, 2, 3, 4) # strides 4, 8, 16, 32
    neck_ch: int = 64
    head_ch: int = 64
    max_params: int = 500_000
    stride: int = 4

    # ---------------- loss ----------------
    gauss_alpha: float = 0.54         # TTFNet-style elliptical gaussian, sigma = alpha*size/6
    min_sigma: float = 0.8            # in output cells, keeps tiny cars visible in the heatmap
    w_hm: float = 1.0
    w_wh: float = 1.0
    w_off: float = 1.0

    # ---------------- optimisation ----------------
    iters: int = 6000
    batch: int = 16
    lr: float = 2e-3
    weight_decay: float = 1e-4
    warmup: int = 200
    eval_every: int = 500
    seed: int = 0
    num_workers: int = 0
    device: str = "auto"              # auto -> cuda / mps / cpu

    # ---------------- decoding / metrics ----------------
    score_floor: float = 0.05         # keep everything above this; thresholds chosen later
    max_dets: int = 500
    match_rule: str = "center"        # "center": centre distance < center_frac*max(gt w,h); "iou"
    center_frac: float = 0.5
    iou_thr: float = 0.3              # for match_rule == "iou"
    target_fa_per_min: float = 30.0   # for the second threshold choice
    iter_choice_tolerance: float = 0.01  # earliest iteration within 1% of best mean fold AP

    @property
    def f_px(self) -> float:
        return (self.target_width / 2) / math.tan(math.radians(self.hfov_deg) / 2)

    def distance_m(self, w_px, h_px):
        import numpy as np
        size = np.sqrt(np.maximum(np.asarray(w_px) * np.asarray(h_px), 1e-6))
        return self.f_px * self.l_real_m / size

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path) as f:
            d = json.load(f)
        for k, v in list(d.items()):
            if isinstance(v, list):
                d[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)
        return cls(**d)


def is_forbidden(clip: str, cfg: Config) -> bool:
    """True for test clips. Matches whole name tokens: 'eval_city...', 'ADD', 'eval_ADD_...'."""
    import re
    tokens = [t for t in re.split(r"[^a-z0-9]+", clip.lower()) if t]
    return any(t.startswith(p) for t in tokens for p in cfg.forbidden_clip_patterns)
