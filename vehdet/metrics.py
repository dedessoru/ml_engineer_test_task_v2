"""Per-band detection metrics.

Matching: greedy by descending score (COCO style). A prediction matches the
unmatched GT that satisfies the rule and is closest (centre rule) or has the
highest IoU (iou rule). Because matching is greedy by score, the matching of
predictions above any threshold t is the same as matching only those
predictions, so one matching serves the whole threshold sweep.

Bands: a GT box belongs to the band of its estimated distance. A prediction
belongs to the band of its OWN size. Detection rate of band b counts GT in b;
false positives of band b count unmatched predictions whose own size falls in b.
GT below cfg.min_box_px is ignored, and predictions matched to it are ignored.
Predictions matched to GT of another band are TP for that GT's band and do not
count as FP anywhere.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import box_band


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


@dataclass
class FrameMatch:
    clip: str
    time_sec: float | None
    gt_band: np.ndarray        # (G,)
    gt_best: np.ndarray        # (G,) score of the prediction matched to it, -1 if none
    gt_boxes: np.ndarray
    pr_score: np.ndarray       # (P,)
    pr_band: np.ndarray        # (P,) own-size band
    pr_status: np.ndarray      # (P,) 1=TP, 0=FP, 2=ignored
    pr_gt_band: np.ndarray     # (P,) band of matched GT, -9 if none


def match_frame(gt, pred, cfg, rule=None, clip="", time_sec=None, iou_thr=None) -> FrameMatch:
    rule = rule or cfg.match_rule
    iou_thr = cfg.iou_thr if iou_thr is None else iou_thr
    gt = np.asarray(gt, np.float32).reshape(-1, 4)
    pred = np.asarray(pred, np.float32).reshape(-1, 5)
    order = np.argsort(-pred[:, 4], kind="stable")
    pred = pred[order]
    gb = box_band(cfg, gt)
    pb = box_band(cfg, pred[:, :4]) if len(pred) else np.zeros(0, np.int64)
    G, P = len(gt), len(pred)
    gt_best = np.full(G, -1.0)
    status = np.zeros(P, np.int64)
    pr_gt_band = np.full(P, -9, np.int64)
    if G and P:
        if rule == "iou":
            q = iou_matrix(pred[:, :4], gt)
            ok = q >= iou_thr
            cost = -q
        else:
            pc = np.stack([(pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2], 1)
            gc = np.stack([(gt[:, 0] + gt[:, 2]) / 2, (gt[:, 1] + gt[:, 3]) / 2], 1)
            dist = np.linalg.norm(pc[:, None] - gc[None], axis=2)
            lim = cfg.center_frac * np.maximum(gt[:, 2] - gt[:, 0], gt[:, 3] - gt[:, 1])
            ok = dist < lim[None]
            cost = dist
        used = np.zeros(G, bool)
        for i in range(P):
            cand = np.where(ok[i] & ~used)[0]
            if len(cand) == 0:
                continue
            j = cand[np.argmin(cost[i, cand])]
            used[j] = True
            gt_best[j] = pred[i, 4]
            pr_gt_band[i] = gb[j]
            status[i] = 2 if gb[j] < 0 else 1
    return FrameMatch(clip, time_sec, gb, gt_best, gt, pred[:, 4], pb, status, pr_gt_band)


def _band_counts(matches, band, thr):
    n_gt = tp_gt = fp = tp_pr = 0
    for m in matches:
        g = m.gt_band == band
        n_gt += int(g.sum())
        tp_gt += int((g & (m.gt_best >= thr)).sum())
        a = m.pr_score >= thr
        fp += int((a & (m.pr_status == 0) & (m.pr_band == band)).sum())
        tp_pr += int((a & (m.pr_status == 1) & (m.pr_gt_band == band)).sum())
    return n_gt, tp_gt, fp, tp_pr


def summarize(matches, cfg, thr, fps, bands=None):
    """Metrics at one threshold. bands: list of band indices, or None for each band + 'all'."""
    minutes = len(matches) / fps / 60.0
    out = {}
    groups = [[i] for i in range(len(cfg.bands))] + [list(range(len(cfg.bands)))]
    names = list(cfg.band_names) + ["all(0-400)"]
    for name, grp in zip(names, groups):
        n_gt = tp_gt = fp = tp_pr = 0
        for b in grp:
            a, c, d, e = _band_counts(matches, b, thr)
            n_gt += a; tp_gt += c; fp += d; tp_pr += e
        dr = tp_gt / n_gt if n_gt else float("nan")
        prec = tp_pr / (tp_pr + fp) if (tp_pr + fp) else float("nan")
        out[name] = dict(n_gt=n_gt, tp=tp_gt, fp=fp, detection_rate=dr, precision=prec,
                         fa_per_min=fp / minutes if minutes else float("nan"),
                         f1=(2 * dr * prec / (dr + prec)) if (dr == dr and prec == prec and dr + prec) else 0.0,
                         noisy=n_gt < 30)
    out["_frames"] = len(matches)
    out["_minutes"] = minutes
    out["_ignored_gt_small"] = int(sum((m.gt_band < 0).sum() for m in matches))
    return out


def average_precision(matches, cfg, band_group):
    """VOC-style all-point AP for GT in band_group; FP = unmatched preds of own band in group."""
    scores, tps = [], []
    n_gt = 0
    for m in matches:
        n_gt += int(np.isin(m.gt_band, band_group).sum())
        for s, st, pb, gbb in zip(m.pr_score, m.pr_status, m.pr_band, m.pr_gt_band):
            if st == 1 and gbb in band_group:
                scores.append(s); tps.append(1)
            elif st == 0 and pb in band_group:
                scores.append(s); tps.append(0)
    if n_gt == 0:
        return float("nan")
    if not scores:
        return 0.0
    o = np.argsort(-np.array(scores))
    tp = np.array(tps)[o]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [rec[-1]]])
    mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def ap_table(matches, cfg):
    t = {name: average_precision(matches, cfg, [i]) for i, name in enumerate(cfg.band_names)}
    t["all(0-400)"] = average_precision(matches, cfg, list(range(len(cfg.bands))))
    return t


def sweep(matches, cfg, fps, thresholds=None):
    thresholds = np.round(np.arange(cfg.score_floor, 0.951, 0.01), 3) if thresholds is None else thresholds
    return [(float(t), summarize(matches, cfg, t, fps)) for t in thresholds]


def choose_thresholds(matches, cfg, fps):
    rows = sweep(matches, cfg, fps)
    best = max(rows, key=lambda r: r[1]["all(0-400)"]["f1"])
    ok = [r for r in rows if r[1]["all(0-400)"]["fa_per_min"] <= cfg.target_fa_per_min]
    fa = ok[0] if ok else rows[-1]   # lowest threshold that meets the FA target = highest recall
    return {
        "max_f1": {"threshold": best[0], "metrics_on_pooled_val": best[1]},
        "target_fa": {"threshold": fa[0], "target_fa_per_min": cfg.target_fa_per_min,
                      "met": bool(ok), "metrics_on_pooled_val": fa[1]},
    }


# --------------------------------------------------------------------------- time to first detection

def link_gt_tracks(frames_gt, max_gap=1):
    """Greedy linking of GT boxes across frames of one clip (for time to first detection).
    frames_gt: list of (time_sec, Nx4). A track may skip up to max_gap frames.
    Returns list of tracks, each a list of (frame_idx, box_idx)."""
    tracks, active = [], []          # active: [track_id, last_frame, last_box]
    for fi, (_, gt) in enumerate(frames_gt):
        gt = np.asarray(gt, np.float32).reshape(-1, 4)
        gc = (gt[:, :2] + gt[:, 2:]) / 2
        active = [a for a in active if fi - a[1] <= max_gap + 1]
        taken = set()
        for a in sorted(active, key=lambda a: -a[1]):
            tid, lf, lb = a
            if not len(gt):
                break
            lim = 1.5 * max(lb[2] - lb[0], lb[3] - lb[1]) * (fi - lf)
            d = np.linalg.norm(gc - (lb[:2] + lb[2:]) / 2, axis=1)
            for j in np.argsort(d):
                if d[j] >= lim:
                    break
                if j not in taken:
                    taken.add(j); tracks[tid].append((fi, int(j)))
                    a[1], a[2] = fi, gt[j]
                    break
        for j in range(len(gt)):
            if j not in taken:
                tracks.append([(fi, j)]); active.append([len(tracks) - 1, fi, gt[j]])
    return tracks


def time_to_first_detection(matches_one_clip, cfg, thr, fps):
    """matches must be in time order and all from one clip. Band = GT band at first appearance."""
    frames_gt = [(m.time_sec, m.gt_boxes) for m in matches_one_clip]
    tracks = link_gt_tracks(frames_gt)
    per_band = {n: [] for n in cfg.band_names}
    never = {n: 0 for n in cfg.band_names}
    for tr in tracks:
        f0, j0 = tr[0]
        b0 = matches_one_clip[f0].gt_band[j0]
        if b0 < 0 or b0 >= len(cfg.bands) or len(tr) < 2:
            continue
        name = cfg.band_names[b0]
        t0 = matches_one_clip[f0].time_sec if matches_one_clip[f0].time_sec is not None else f0 / fps
        hit = None
        for fi, j in tr:
            if matches_one_clip[fi].gt_best[j] >= thr:
                hit = matches_one_clip[fi].time_sec if matches_one_clip[fi].time_sec is not None else fi / fps
                break
        if hit is None:
            never[name] += 1
        else:
            per_band[name].append(hit - t0)
    return {n: dict(tracks=len(per_band[n]) + never[n], detected=len(per_band[n]), never=never[n],
                    median_s=float(np.median(per_band[n])) if per_band[n] else float("nan"),
                    mean_s=float(np.mean(per_band[n])) if per_band[n] else float("nan"))
            for n in cfg.band_names}


def format_table(summary, ap=None):
    lines = [f"{'band':<12}{'GT':>6}{'TP':>6}{'FP':>6}{'DR':>8}{'Prec':>8}{'FA/min':>9}{'AP':>7}"]
    for name, r in summary.items():
        if name.startswith("_"):
            continue
        a = ap.get(name, float("nan")) if ap else float("nan")
        lines.append(f"{name:<12}{r['n_gt']:>6}{r['tp']:>6}{r['fp']:>6}{r['detection_rate']:>8.3f}"
                     f"{r['precision']:>8.3f}{r['fa_per_min']:>9.1f}{a:>7.3f}"
                     + ("  n<30, noisy" if r["noisy"] else ""))
    lines.append(f"frames={summary['_frames']}  minutes={summary['_minutes']:.2f}  "
                 f"ignored small GT={summary['_ignored_gt_small']}")
    return "\n".join(lines)
