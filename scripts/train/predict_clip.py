"""Run the FROZEN final model on a folder of frames.

Every call is appended to runs/final/eval_access_log.txt (audit trail for rule 1).
Refuses to run unless runs/final/FROZEN exists.

Outputs in --out:
  labels/<frame>.txt     YOLO "0 cx cy w h conf", normalised to the ORIGINAL frame size
  predictions.csv        frame, x1,y1,x2,y2 (original px), score
  overlay.mp4 (--video)  boxes drawn; green = above threshold

Usage:
  python scripts/train/predict_clip.py --frames data/images/eval_ADD_forward_highway \
      --out runs/final/pred_ADD [--video --fps 5]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2  # noqa: E402

from vehdet.config import Config  # noqa: E402
from vehdet.decode import predict_image  # noqa: E402
from vehdet.train import load_model, pick_device  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model-dir", default="runs/final")
    p.add_argument("--threshold-key", default="max_f1", choices=["max_f1", "target_fa"],
                   help="only used to colour the overlay video; all boxes >= score_floor are saved")
    p.add_argument("--video", action="store_true")
    p.add_argument("--fps", type=float, default=5.0)
    a = p.parse_args()
    md = Path(a.model_dir)
    if not (md / "FROZEN").exists():
        sys.exit(f"{md}/FROZEN missing: run train_final.py first. The test clips are only "
                 "touched by the frozen final model.")
    cfg = Config.from_json(md / "config.json")
    thr = json.loads((md / "thresholds.json").read_text())[a.threshold_key]
    with open(md / "eval_access_log.txt", "a") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tpredict\t{a.frames}\t-> {a.out}\n")
    device = pick_device(cfg)
    model = load_model(cfg, md / "model.pt", device)
    out = Path(a.out); (out / "labels").mkdir(parents=True, exist_ok=True)
    frames = sorted(Path(a.frames).glob("*.png")) + sorted(Path(a.frames).glob("*.jpg"))
    if not frames:
        sys.exit(f"no frames in {a.frames}")
    writer, rows = None, []
    for fp in frames:
        bgr = cv2.imread(str(fp))
        H0, W0 = bgr.shape[:2]
        s = cfg.target_width / W0
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if s != 1:
            rgb = cv2.resize(rgb, (cfg.target_width, round(H0 * s)), interpolation=cv2.INTER_AREA)
        det = predict_image(model, rgb, cfg, device)
        det[:, :4] /= s
        lines = []
        for x1, y1, x2, y2, sc in det:
            rows.append([fp.name, x1, y1, x2, y2, sc])
            lines.append(f"0 {(x1+x2)/2/W0:.6f} {(y1+y2)/2/H0:.6f} {(x2-x1)/W0:.6f} {(y2-y1)/H0:.6f} {sc:.4f}")
        (out / "labels" / (fp.stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
        if a.video:
            vis = bgr.copy()
            for x1, y1, x2, y2, sc in det:
                if sc >= thr:
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            if writer is None:
                writer = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                         a.fps, (W0, H0))
            writer.write(vis)
    if writer:
        writer.release()
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["frame", "x1", "y1", "x2", "y2", "score"]); w.writerows(rows)
    print(f"{len(frames)} frames, {len(rows)} boxes >= {cfg.score_floor} -> {out}")


if __name__ == "__main__":
    main()
