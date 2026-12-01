"""Rule 2 for train clips A-D: compare the auto labels imported into CVAT (data/cvat/*_cvat*.zip,
YOLO26x COCO at conf 0.05 / 0.15 / 0.25) with the hand-reviewed labels (data/labels/train_{A,B,C,D}).

Greedy one-to-one IoU matching (highest IoU first): IoU >= 0.7 unchanged, 0.3-0.7 adjusted,
unmatched auto box = removed, unmatched reviewed box = added.
Imported conf (confirmed by the author): A 0.05, B-D 0.15. The script reports, for each clip, the
variant needing the fewest edits (it matches the imported one) and lists all variants.

Usage: python3 scripts/data/label_edits_AD.py   (needs data/cvat/ locally; not in git)
"""
import glob, json, os, zipfile
import numpy as np

ZIPS = {'A': ['train_A_cvat.zip', 'train_A_cvat_conf015.zip', 'train_A_cvat_conf025.zip'],
        'B': ['train_B_cvat_conf005.zip', 'train_B_cvat_conf015.zip', 'train_B_cvat_conf025.zip'],
        'C': ['train_C_cvat_conf005.zip', 'train_C_cvat_conf015.zip', 'train_C_cvat_conf025.zip'],
        'D': ['train_D_cvat_conf005.zip', 'train_D_cvat_conf015.zip', 'train_D_cvat_conf025.zip']}


def boxes(lines):
    b = []
    for ln in lines:
        v = ln.split()
        if len(v) >= 5:
            cx, cy, w, h = map(float, v[1:5])
            b.append([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
    return np.array(b).reshape(-1, 4)


def iou(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    i = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]); ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return i / np.maximum(aa[:, None] + ab[None] - i, 1e-12)


def compare(auto, final):
    q = iou(auto, final); ua, uf = set(), set(); same = adj = 0
    if q.size:
        for i, j in zip(*np.unravel_index(np.argsort(-q, axis=None), q.shape)):
            if q[i, j] < 0.3:
                break
            if i in ua or j in uf:
                continue
            ua.add(i); uf.add(j)
            if q[i, j] >= 0.7:
                same += 1
            else:
                adj += 1
    return dict(unchanged=same, adjusted=adj, removed=len(auto) - len(ua), added=len(final) - len(uf))


def main():
    out, best = {}, {}
    for clip, zl in ZIPS.items():
        finals = sorted(glob.glob(f'data/labels/train_{clip}/{clip}_*.txt'))
        for zn in zl:
            z = zipfile.ZipFile('data/cvat/' + zn)
            r = dict(frames=len(finals), auto=0, final=0, unchanged=0, adjusted=0, removed=0, added=0)
            for fp in finals:
                idx = os.path.basename(fp).split('_')[1]
                a = boxes(z.read(f'labels/train/frame_{idx}').decode().splitlines())
                f = boxes(open(fp).read().splitlines())
                r['auto'] += len(a); r['final'] += len(f)
                for k, v in compare(a, f).items():
                    r[k] += v
            out[f'{clip}/{zn}'] = r
        cand = {zn: out[f'{clip}/{zn}'] for zn in zl}
        best[clip] = min(cand, key=lambda zn: cand[zn]['adjusted'] + cand[zn]['removed'] + cand[zn]['added'])
    os.makedirs('analysis/label_edits_AD', exist_ok=True)
    json.dump({'all_variants': out, 'most_likely_start': best}, open('analysis/label_edits_AD/summary.json', 'w'), indent=2)
    md = ['# Rule 2: edits of auto labels for train clips A-D', '',
          'Matching: greedy IoU; >= 0.7 unchanged, 0.3-0.7 adjusted. The imported conf variant was not recorded;',
          'the variant needing the fewest edits is taken as the most likely starting point.', '',
          '| Clip | Likely start | Auto | Reviewed | Unchanged | Adjusted | Removed | Added |', '|---|---|---|---|---|---|---|---|']
    tot = dict(auto=0, final=0, unchanged=0, adjusted=0, removed=0, added=0)
    for clip, zn in best.items():
        r = out[f'{clip}/{zn}']
        md.append(f"| {clip} | {zn} | {r['auto']} | {r['final']} | {r['unchanged']} | {r['adjusted']} | {r['removed']} | {r['added']} |")
        for k in tot:
            tot[k] += r[k]
    md.append(f"| **all** | | **{tot['auto']}** | **{tot['final']}** | **{tot['unchanged']}** | **{tot['adjusted']}** | **{tot['removed']}** | **{tot['added']}** |")
    md += ['', '## All variants', '', '| Clip / zip | Auto | Unchanged | Adjusted | Removed | Added |', '|---|---|---|---|---|---|']
    for k, r in out.items():
        md.append(f"| {k} | {r['auto']} | {r['unchanged']} | {r['adjusted']} | {r['removed']} | {r['added']} |")
    open('analysis/label_edits_AD/summary.md', 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md[:12]))


if __name__ == '__main__':
    main()
