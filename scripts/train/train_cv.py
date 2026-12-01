"""Leave-one-video-out cross-validation on the TRAIN clips only (rule 1).

Produces, in runs/cv/:
  fold_<clip>/        log.jsonl, iter_*.pt, last.pt, config.json
  cv_summary.json     chosen iteration count + rule, per-fold tables, pooled tables
  thresholds.json     confidence thresholds chosen on pooled validation predictions
  report.md           human-readable tables (copy what you need into the README)
  curves.png          validation AP per fold vs iteration

Usage (repo root):
  python scripts/train/train_cv.py --smoke          # pipeline check, minutes
  python scripts/train/train_cv.py                  # real run
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np  # noqa: E402

from vehdet.cli import base_parser, resolve_config  # noqa: E402
from vehdet.data import load_clips  # noqa: E402
from vehdet.metrics import ap_table, choose_thresholds, format_table, summarize  # noqa: E402
from vehdet.model import build_model, check_budget  # noqa: E402
from vehdet.train import (load_model, match_frames, pick_device, predict_frames,  # noqa: E402
                          run_training, train_clips)


def main():
    p = base_parser(__doc__)
    p.add_argument("--out", default="runs/cv")
    p.add_argument("--folds", nargs="*", help="only these held-out clips (debug)")
    args = p.parse_args()
    cfg = resolve_config(args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from vehdet.config import Config
    n_params = check_budget(build_model(Config(**{**cfg.__dict__, "pretrained": False})), cfg)
    clips = train_clips(cfg)
    folds = args.folds or clips
    print(f"train clips: {clips}; folds: {folds}")

    histories = {}
    for held in folds:
        tr = [c for c in clips if c != held]
        print(f"\n=== fold: validate on {held}, train on {tr} ===")
        _, hist = run_training(cfg, tr, out / f"fold_{held}", val_clips=[held])
        histories[held] = hist

    # ---- choose iteration count: mean over folds of validation AP (0-400 m, centre rule)
    iters = sorted({h["iter"] for hs in histories.values() for h in hs})
    mean_ap = []
    for it in iters:
        v = [h["val_ap"]["all(0-400)"] for hs in histories.values() for h in hs if h["iter"] == it]
        v = [x for x in v if x == x]
        mean_ap.append(float(np.mean(v)) if v else float("nan"))
    best = np.nanmax(mean_ap)
    chosen = next(it for it, a in zip(iters, mean_ap) if a >= best * (1 - cfg.iter_choice_tolerance))
    rule = (f"earliest evaluated iteration whose mean validation AP(0-400 m) over "
            f"{len(histories)} folds is within {cfg.iter_choice_tolerance:.0%} of the best")
    print(f"\nchosen iteration: {chosen} ({rule}); mean AP by iter: "
          + ", ".join(f"{i}:{a:.3f}" for i, a in zip(iters, mean_ap)))

    # ---- pooled validation predictions, each from its own fold's checkpoint at `chosen`
    device = pick_device(cfg)
    pooled, pooled_iou05, per_fold = [], [], {}
    for held in folds:
        model = load_model(cfg, out / f"fold_{held}" / f"iter_{chosen:06d}.pt", device)
        frames = load_clips(cfg.data_root, [held], cfg)[0]
        preds = predict_frames(model, frames, cfg, device)
        m = match_frames(frames, preds, cfg)
        m05 = match_frames(frames, preds, cfg, rule="iou", iou_thr=0.5)
        per_fold[held] = {"matches": m, "ap": ap_table(m, cfg), "ap_iou05": ap_table(m05, cfg)}
        pooled += m; pooled_iou05 += m05

    th = choose_thresholds(pooled, cfg, cfg.train_fps)
    thresholds = {k: v["threshold"] for k, v in th.items()}
    thresholds.update({"chosen_on": "pooled leave-one-video-out validation predictions of train clips",
                       "target_fa_per_min": cfg.target_fa_per_min,
                       "target_fa_met": th["target_fa"]["met"], "match_rule": cfg.match_rule,
                       "center_frac": cfg.center_frac, "min_box_px": cfg.min_box_px})
    (out / "thresholds.json").write_text(json.dumps(thresholds, indent=2))

    # ---- report
    md = ["# Cross-validation report\n",
          f"Parameters: {n_params:,d} (budget < {cfg.max_params:,d}); backbone {cfg.backbone}, "
          f"neck/head {cfg.neck_ch}/{cfg.head_ch} ch, stride {cfg.stride}.",
          f"Matching: {cfg.match_rule} (centre distance < {cfg.center_frac} x max GT side). "
          f"GT and predictions below {cfg.min_box_px} px are ignored.",
          f"Chosen iteration count: **{chosen}** ({rule}).",
          f"Thresholds (pooled validation): max-F1 = {thresholds['max_f1']}, "
          f"FA<= {cfg.target_fa_per_min}/min = {thresholds['target_fa']}"
          + ("" if th["target_fa"]["met"] else " (target NOT met at any threshold)") + "\n"]
    summary = {"n_params": n_params, "chosen_iter": chosen, "rule": rule, "iters": iters,
               "mean_ap": mean_ap, "thresholds": thresholds, "folds": {}}
    for key in ("max_f1", "target_fa"):
        t = thresholds[key]
        md.append(f"\n## Threshold {key} = {t}\n")
        md.append("### Pooled validation\n```\n" + format_table(summarize(pooled, cfg, t, cfg.train_fps),
                                                                ap_table(pooled, cfg)) + "\n```")
        for held in folds:
            s = summarize(per_fold[held]["matches"], cfg, t, cfg.train_fps)
            md.append(f"### Fold: validate on {held}\n```\n" + format_table(s, per_fold[held]["ap"]) + "\n```")
            summary["folds"].setdefault(held, {})[key] = {k: v for k, v in s.items()}
    md.append("\n## Bonus: AP@0.5 (standard IoU matching)\n```")
    md.append(json.dumps({"pooled": ap_table(pooled_iou05, cfg),
                          **{h: per_fold[h]["ap_iou05"] for h in folds}}, indent=1))
    md.append("```\n\nNotes: 'n<30, noisy' marks bands with fewer than 30 GT boxes. A fold whose held-out "
              "clip holds most of the 200-400 m boxes leaves little far-band data for training "
              "(see far_band_source_boxes in each fold's log.jsonl).")
    for held in folds:
        summary["folds"].setdefault(held, {})["ap"] = per_fold[held]["ap"]
        summary["folds"][held]["ap_iou05"] = per_fold[held]["ap_iou05"]
    (out / "report.md").write_text("\n".join(md))
    (out / "cv_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(7, 4))
        for held, hs in histories.items():
            plt.plot([h["iter"] for h in hs], [h["val_ap"]["all(0-400)"] for h in hs], label=f"val {held}")
        plt.plot(iters, mean_ap, "k--", label="mean")
        plt.axvline(chosen, color="gray", lw=0.8)
        plt.xlabel("iteration"); plt.ylabel("val AP 0-400 m (centre match)"); plt.legend(); plt.tight_layout()
        plt.savefig(out / "curves.png", dpi=120)
    except Exception as e:
        print("plot skipped:", e)
    print("\n".join(md))
    print(f"\nwrote {out/'report.md'}, {out/'cv_summary.json'}, {out/'thresholds.json'}")


if __name__ == "__main__":
    main()
