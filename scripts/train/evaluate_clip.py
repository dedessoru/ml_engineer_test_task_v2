"""Score saved predictions of the frozen model against GT of one clip. Run ONCE per test clip,
after train_final.py, and do not change anything afterwards (rule 1).

Usage:
  python scripts/train/evaluate_clip.py --name ADD \
      --frames data/images/eval_ADD_forward_highway \
      --gt     <folder with reviewed YOLO txt labels> \
      --pred   runs/final/pred_ADD/labels \
      --fps 5 [--times frames.csv] [--overlays 5]

Writes runs/final/eval_<name>/report.md, metrics.json and overlay PNGs
(GT green, prediction above threshold red).
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from vehdet.config import Config  # noqa: E402
from vehdet.metrics import ap_table, format_table, match_frame, summarize, time_to_first_detection  # noqa: E402


def read(path, W, H, with_score):
    out = []
    if path.exists():
        for ln in path.read_text().split("\n"):
            v = ln.split()
            if len(v) < 5:
                continue
            cx, cy, w, h = (float(x) for x in v[1:5])
            b = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
            if with_score:
                b.append(float(v[5]) if len(v) > 5 else 1.0)
            out.append(b)
    return np.array(out, np.float32).reshape(-1, 5 if with_score else 4)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--gt", required=True)
    p.add_argument("--pred", required=True)
    p.add_argument("--fps", type=float, required=True)
    p.add_argument("--times", help="CSV with frame_file,time_sec (exact PTS); default index/fps")
    p.add_argument("--model-dir", default="runs/final")
    p.add_argument("--overlays", type=int, default=5)
    p.add_argument("--ignore-above-y", type=float, default=None,
                   help="exclude GT and predictions with centre y < this value (px, original resolution)")
    a = p.parse_args()
    md = Path(a.model_dir)
    cfg = Config.from_json(md / "config.json")
    th = json.loads((md / "thresholds.json").read_text())
    with open(md / "eval_access_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tevaluate\t{a.name}\t{a.gt}\n")
    times = {}
    if a.times:
        with open(a.times) as f:
            times = {Path(r["frame_file"]).stem: float(r["time_sec"]) for r in csv.DictReader(f)}
    frames = sorted(Path(a.frames).glob("*.png")) + sorted(Path(a.frames).glob("*.jpg"))
    data = []
    for i, fp in enumerate(frames):
        H0, W0 = cv2.imread(str(fp)).shape[:2]
        s = cfg.target_width / W0
        gt = read(Path(a.gt) / (fp.stem + ".txt"), W0, H0, False) * s
        pr = read(Path(a.pred) / (fp.stem + ".txt"), W0, H0, True)
        pr[:, :4] *= s
        if a.ignore_above_y is not None:
            # filter GT and predictions whose centre y (original px) < ignore_above_y
            y_thr = a.ignore_above_y * s
            if len(gt):
                gt = gt[((gt[:, 1] + gt[:, 3]) / 2) >= y_thr]
            if len(pr):
                pr = pr[((pr[:, 1] + pr[:, 3]) / 2) >= y_thr]
        data.append((fp, s, times.get(fp.stem, i / a.fps), gt, pr))
    out = Path(md / f"eval_{a.name}"); out.mkdir(parents=True, exist_ok=True)

    res, md_lines = {}, [f"# Evaluation on {a.name}\n", f"frames={len(data)}, fps={a.fps}, "
                         f"duration={len(data)/a.fps:.1f} s. Thresholds were fixed on train-clip CV before this run.\n"]
    m_c = [match_frame(g, p_, cfg, clip=a.name, time_sec=t) for _, _, t, g, p_ in data]
    m_i3 = [match_frame(g, p_, cfg, rule="iou", iou_thr=0.3, clip=a.name, time_sec=t) for _, _, t, g, p_ in data]
    m_i5 = [match_frame(g, p_, cfg, rule="iou", iou_thr=0.5, clip=a.name, time_sec=t) for _, _, t, g, p_ in data]
    ap_c, ap5 = ap_table(m_c, cfg), ap_table(m_i5, cfg)
    for key in ("max_f1", "target_fa"):
        t = th[key]
        s_c, s_i = summarize(m_c, cfg, t, a.fps), summarize(m_i3, cfg, t, a.fps)
        tt = time_to_first_detection(m_c, cfg, t, a.fps)
        res[key] = {"threshold": t, "centre_rule": s_c, "iou0.3": s_i, "ttfd": tt}
        md_lines += [f"\n## Threshold {key} = {t}\n", "Centre-distance matching (primary):\n```",
                     format_table(s_c, ap_c), "```", "IoU >= 0.3 matching (comparison):\n```",
                     format_table(s_i), "```", "Time to first detection (s, GT tracks linked across frames):\n```",
                     json.dumps(tt, indent=1), "```"]
    res["ap_centre"], res["ap_iou0.5"] = ap_c, ap5
    md_lines += ["\n## Bonus mAP@0.5 (IoU)\n```", json.dumps(ap5, indent=1), "```"]
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "report.md").write_text("\n".join(md_lines))

    thr = th["max_f1"]
    for k in np.linspace(0, len(data) - 1, min(a.overlays, len(data))).astype(int):
        fp, s, _, gt, pr = data[k]
        img = cv2.imread(str(fp))
        for b in gt / s:
            cv2.rectangle(img, tuple(b[:2].astype(int)), tuple(b[2:4].astype(int)), (0, 255, 0), 2)
        for b in pr[pr[:, 4] >= thr]:
            q = b[:4] / s
            cv2.rectangle(img, tuple(q[:2].astype(int)), tuple(q[2:].astype(int)), (0, 0, 255), 1)
        cv2.imwrite(str(out / f"overlay_{fp.stem}.png"), img)
    print("\n".join(md_lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
