import numpy as np
import torch
import torch.nn.functional as F

from .data import to_input


@torch.no_grad()
def decode(out, cfg, img_hw=None):
    """Return list (per image) of Nx5 arrays x1,y1,x2,y2,score in input pixels."""
    hm = torch.sigmoid(out["hm"])
    keep = F.max_pool2d(hm, 3, stride=1, padding=1) == hm
    hm = hm * keep
    B, _, H, W = hm.shape
    k = min(cfg.max_dets, H * W)
    scores, idx = hm.view(B, -1).topk(k)
    ys, xs = (idx // W).float(), (idx % W).float()
    wh = out["wh"].view(B, 2, -1).gather(2, idx.unsqueeze(1).expand(-1, 2, -1))
    off = out["off"].view(B, 2, -1).gather(2, idx.unsqueeze(1).expand(-1, 2, -1))
    s = cfg.stride
    cx, cy = (xs + off[:, 0]) * s, (ys + off[:, 1]) * s
    w, h = torch.exp(wh[:, 0]) * s, torch.exp(wh[:, 1]) * s
    boxes = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, scores], 2).cpu().numpy()
    res = []
    for b in boxes:
        b = b[b[:, 4] >= cfg.score_floor]
        if img_hw is not None:
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, img_hw[1])
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, img_hw[0])
        size = np.sqrt(np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 0))
        res.append(b[size >= cfg.min_box_px])
    return res


@torch.no_grad()
def predict_image(model, img, cfg, device):
    """img: HxWx3 uint8 RGB already at cfg.target_width. Returns Nx5."""
    model.eval()
    x = to_input(img).to(device)
    out = model(x)
    return decode(out, cfg, img.shape[:2])[0]
