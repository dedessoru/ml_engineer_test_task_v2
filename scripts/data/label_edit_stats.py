"""Compare reviewed CVAT labels (ADD) against FROZEN original YOLO predictions.

Counts per frame: how many boxes were removed (original FP), added (missed FN),
and kept unchanged. Finds nested box pairs in the reviewed labels.

Outputs (written to --out):
  summary.md          per-frame table + totals
  nested_boxes.csv    pairs where one reviewed box is mostly inside another

Usage (from repo root):
  python scripts/label_edit_stats.py --ignore-above-y 100
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def parse_yolo(path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Return Nx4 float32 array of [x1, y1, x2, y2] in pixels. Empty -> (0,4)."""
    if not path.exists():
        return np.zeros((0, 4), np.float32)
    boxes = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
        boxes.append([
            (cx - w / 2) * img_w,
            (cy - h / 2) * img_h,
            (cx + w / 2) * img_w,
            (cy + h / 2) * img_h,
        ])
    return np.array(boxes, np.float32).reshape(-1, 4)


def filter_above_y(boxes: np.ndarray, ignore_above_y: float | None, img_h: int) -> np.ndarray:
    """Drop boxes whose centre y is above (less than) ignore_above_y pixels."""
    if ignore_above_y is None or len(boxes) == 0:
        return boxes
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    return boxes[cy >= ignore_above_y]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return MxN IoU matrix for M boxes in a and N boxes in b."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1[:, None], bx1[None, :])
    iy1 = np.maximum(ay1[:, None], by1[None, :])
    ix2 = np.minimum(ax2[:, None], bx2[None, :])
    iy2 = np.minimum(ay2[:, None], by2[None, :])
    inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0).astype(np.float32)


def match_greedy(rev: np.ndarray, orig: np.ndarray, iou_thr: float = 0.5):
    """Greedy match reviewed vs original boxes by descending IoU.

    Returns (matched_rev, matched_orig, added_rev_idx, removed_orig_idx).
    """
    iou = iou_matrix(rev, orig)
    matched_r, matched_o = set(), set()
    # sort candidate pairs by IoU descending
    ri, oi = np.unravel_index(np.argsort(-iou, axis=None), iou.shape)
    for r, o in zip(ri.tolist(), oi.tolist()):
        if iou[r, o] < iou_thr:
            break
        if r not in matched_r and o not in matched_o:
            matched_r.add(r)
            matched_o.add(o)
    added = [i for i in range(len(rev)) if i not in matched_r]
    removed = [i for i in range(len(orig)) if i not in matched_o]
    return matched_r, matched_o, added, removed


def find_nested(boxes: np.ndarray, containment_thr: float = 0.7) -> list[tuple]:
    """Return list of (i, j) pairs where box i is mostly contained in box j."""
    pairs = []
    n = len(boxes)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            # intersection / area_of_i
            ix1 = max(boxes[i, 0], boxes[j, 0])
            iy1 = max(boxes[i, 1], boxes[j, 1])
            ix2 = min(boxes[i, 2], boxes[j, 2])
            iy2 = min(boxes[i, 3], boxes[j, 3])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            if area_i > 0 and inter / area_i >= containment_thr:
                pairs.append((i, j))
    return pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reviewed", "--final", default="data/hand/ADD_reviewed/labels/train",
                   dest="reviewed",
                   help="dir with reviewed YOLO label .txt files")
    p.add_argument("--original", "--auto", default="data/predictions/eval_ADD_forward_highway_imgsz1920_conf005_FROZEN",
                   dest="original",
                   help="dir with original FROZEN YOLO label .txt files")
    p.add_argument("--out", default="analysis/label_edits_ADD")
    p.add_argument("--img-w", type=int, default=1920)
    p.add_argument("--img-h", type=int, default=1080)
    p.add_argument("--ignore-above-y", type=float, default=None,
                   help="exclude boxes (both reviewed and original) with centre y < this value (px)")
    p.add_argument("--iou-match", type=float, default=0.5,
                   help="IoU threshold for counting a reviewed box as matching an original box")
    args = p.parse_args()

    rev_dir = Path(args.reviewed)
    orig_dir = Path(args.original)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = sorted(set(
        [p.stem for p in rev_dir.glob("*.txt")] +
        [p.stem for p in orig_dir.glob("*.txt")]
    ))
    if not frames:
        raise FileNotFoundError(f"No .txt files found in {rev_dir} or {orig_dir}")

    rows = []
    nested_rows = []
    totals = dict(n_orig=0, n_rev=0, n_matched=0, n_added=0, n_removed=0)

    for stem in sorted(frames):
        orig_boxes = parse_yolo(orig_dir / f"{stem}.txt", args.img_w, args.img_h)
        rev_boxes  = parse_yolo(rev_dir  / f"{stem}.txt", args.img_w, args.img_h)

        orig_boxes = filter_above_y(orig_boxes, args.ignore_above_y, args.img_h)
        rev_boxes  = filter_above_y(rev_boxes,  args.ignore_above_y, args.img_h)

        _, _, added_idx, removed_idx = match_greedy(rev_boxes, orig_boxes, args.iou_match)
        n_matched = len(rev_boxes) - len(added_idx)

        rows.append(dict(frame=stem, n_orig=len(orig_boxes), n_rev=len(rev_boxes),
                         n_matched=n_matched, n_added=len(added_idx), n_removed=len(removed_idx)))
        totals["n_orig"]    += len(orig_boxes)
        totals["n_rev"]     += len(rev_boxes)
        totals["n_matched"] += n_matched
        totals["n_added"]   += len(added_idx)
        totals["n_removed"] += len(removed_idx)

        # nested pairs in reviewed labels only
        if len(rev_boxes) >= 2:
            for (i, j) in find_nested(rev_boxes):
                b_i, b_j = rev_boxes[i], rev_boxes[j]
                nested_rows.append({
                    "frame": stem,
                    "inner_idx": i,
                    "outer_idx": j,
                    "inner_x1": round(float(b_i[0]), 1),
                    "inner_y1": round(float(b_i[1]), 1),
                    "inner_x2": round(float(b_i[2]), 1),
                    "inner_y2": round(float(b_i[3]), 1),
                    "outer_x1": round(float(b_j[0]), 1),
                    "outer_y1": round(float(b_j[1]), 1),
                    "outer_x2": round(float(b_j[2]), 1),
                    "outer_y2": round(float(b_j[3]), 1),
                })

    n_frames = len(rows)

    # --- summary.md ---
    md_lines = [
        "# ADD Label Edit Statistics\n",
        f"Reviewed labels: `{rev_dir}`  ",
        f"Original predictions: `{orig_dir}`  ",
        f"ignore_above_y: **{args.ignore_above_y}** px  ",
        f"IoU match threshold: {args.iou_match}  ",
        f"Frames: {n_frames}\n",
        "## Per-frame summary\n",
        "| frame | orig | reviewed | matched | added | removed |",
        "|-------|------|----------|---------|-------|---------|",
    ]
    for r in rows:
        md_lines.append(f"| {r['frame']} | {r['n_orig']} | {r['n_rev']} | "
                        f"{r['n_matched']} | {r['n_added']} | {r['n_removed']} |")
    md_lines.append(f"| **TOTAL** | **{totals['n_orig']}** | **{totals['n_rev']}** | "
                    f"**{totals['n_matched']}** | **{totals['n_added']}** | **{totals['n_removed']}** |")
    md_lines += [
        "\n## Averages per frame\n",
        f"- Original boxes/frame: {totals['n_orig']/n_frames:.1f}",
        f"- Reviewed boxes/frame: {totals['n_rev']/n_frames:.1f}",
        f"- Removed (FP from YOLO)/frame: {totals['n_removed']/n_frames:.1f}",
        f"- Added (FN missed by YOLO)/frame: {totals['n_added']/n_frames:.1f}",
        f"\nNested box pairs in reviewed labels: **{len(nested_rows)}** "
        f"(see nested_boxes.csv)",
    ]

    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n")
    print((out_dir / "summary.md").read_text())

    # --- nested_boxes.csv ---
    if nested_rows:
        with open(out_dir / "nested_boxes.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(nested_rows[0].keys()))
            w.writeheader(); w.writerows(nested_rows)
        print(f"\nnested_boxes.csv: {len(nested_rows)} pairs")
    else:
        (out_dir / "nested_boxes.csv").write_text(
            "frame,inner_idx,outer_idx,inner_x1,inner_y1,inner_x2,inner_y2,"
            "outer_x1,outer_y1,outer_x2,outer_y2\n")
        print("\nnested_boxes.csv: 0 pairs")

    # save ignore_region.json
    ignore_json = {
        "ignore_above_y_px": args.ignore_above_y,
        "reason": "Region above the overpass is not visible from the drone and was not labelled."
    }
    (out_dir / "ignore_region.json").write_text(json.dumps(ignore_json, indent=2) + "\n")
    print(f"wrote {out_dir}/ignore_region.json")


if __name__ == "__main__":
    main()
