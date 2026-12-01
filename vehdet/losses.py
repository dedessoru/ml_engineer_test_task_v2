import torch
import torch.nn.functional as F


def focal_loss(logits, gt, ign, alpha=2.0, beta=4.0):
    """CornerNet penalty-reduced focal loss; cells with ign=1 contribute nothing."""
    p = torch.sigmoid(logits).clamp(1e-4, 1 - 1e-4)
    pos = gt.eq(1).float()
    neg = (1 - pos) * (1 - ign)
    pos_loss = torch.log(p) * (1 - p) ** alpha * pos
    neg_loss = torch.log(1 - p) * p ** alpha * (1 - gt) ** beta * neg
    n = pos.sum().clamp(min=1.0)
    return -(pos_loss.sum() + neg_loss.sum()) / n


def gather(feat, ind):
    B, C = feat.shape[:2]
    f = feat.view(B, C, -1).permute(0, 2, 1)                 # B, HW, C
    return f.gather(1, ind.unsqueeze(2).expand(-1, -1, C))   # B, K, C


def reg_l1(pred, ind, mask, target):
    p = gather(pred, ind)
    m = mask.unsqueeze(2)
    return (F.l1_loss(p * m, target * m, reduction="sum") / (m.sum() * 2).clamp(min=1.0))


def total_loss(out, batch, cfg):
    l_hm = focal_loss(out["hm"], batch["hm"], batch["ign"])
    l_wh = reg_l1(out["wh"], batch["ind"], batch["mask"], batch["wh"])
    l_off = reg_l1(out["off"], batch["ind"], batch["mask"], batch["off"])
    loss = cfg.w_hm * l_hm + cfg.w_wh * l_wh + cfg.w_off * l_off
    return loss, {"hm": l_hm.item(), "wh": l_wh.item(), "off": l_off.item()}
