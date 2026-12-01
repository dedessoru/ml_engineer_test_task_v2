"""Synthetic data in the data/prepared layout, ONLY for testing the pipeline.
python tests/make_synthetic.py --out /tmp/synth_prepared
"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

SPEC = {  # clip: (W, H, frames, n_cars, size range px at native res)
    "A": (1920, 1080, 6, 40, (9, 16)),
    "B": (3840, 2160, 6, 25, (14, 90)),
    "C": (3840, 2160, 5, 20, (40, 200)),
    "D": (3840, 2160, 5, 30, (40, 150)),
    "eval_should_be_skipped": (1920, 1080, 2, 5, (20, 40)),
}


def frame(rng, W, H, n, rng_sz):
    img = np.full((H, W, 3), 0, np.uint8)
    img[:] = rng.integers(70, 110, 3)
    img = cv2.add(img, rng.normal(0, 12, img.shape).clip(-40, 40).astype(np.int8).astype(np.uint8) * 0)
    noise = rng.normal(0, 10, (H // 8, W // 8, 3))
    img = np.clip(img.astype(np.float32) + cv2.resize(noise, (W, H)), 0, 255).astype(np.uint8)
    boxes = []
    for _ in range(n):
        L = rng.uniform(*rng_sz); Wc = L * rng.uniform(0.4, 0.6)
        horiz = rng.random() < 0.5
        w, h = (L, Wc) if horiz else (Wc, L)
        x, y = rng.uniform(0, W - w), rng.uniform(0, H - h)
        col = tuple(int(c) for c in rng.integers(0, 255, 3))
        cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col, -1)
        cv2.rectangle(img, (int(x + w * .25), int(y + h * .25)), (int(x + w * .6), int(y + h * .75)), (20, 20, 30), -1)
        boxes.append((x, y, w, h))
    for _ in range(30):  # unlabeled distractors (traffic lights, glare)
        x, y = rng.integers(0, W - 5), rng.integers(0, H - 5)
        cv2.rectangle(img, (int(x), int(y)), (int(x + 3), int(y + 3)), (240, 240, 200), -1)
    return img, boxes


def main():
    p = argparse.ArgumentParser(); p.add_argument("--out", required=True); a = p.parse_args()
    root = Path(a.out); rng = np.random.default_rng(0); rows = []
    for clip, (W, H, nf, n, sz) in SPEC.items():
        (root / "images" / clip).mkdir(parents=True, exist_ok=True)
        (root / "labels" / clip).mkdir(parents=True, exist_ok=True)
        for i in range(nf):
            img, boxes = frame(rng, W, H, n, sz)
            name = f"{clip}_{i:06d}"
            cv2.imwrite(str(root / "images" / clip / f"{name}.png"), img)
            lines = [f"0 {(x+w/2)/W:.6f} {(y+h/2)/H:.6f} {w/W:.6f} {h/H:.6f}" for x, y, w, h in boxes]
            if clip == "A" and i == 0:
                lines.append(lines[0])            # exact duplicate -> must be dropped
            (root / "labels" / clip / f"{name}.txt").write_text("\n".join(lines) + "\n")
            rows.append(dict(clip=clip, frame_file=f"{name}.png", source_file="synthetic", frame_idx=i,
                             time_sec=float(i), W_px=W, H_px=H, n_boxes=len(lines)))
    with open(root / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", root)


if __name__ == "__main__":
    main()
