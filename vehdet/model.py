"""CenterNet-style single-class detector, stride 4, < 500k parameters."""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


def dw_sep(cin: int, cout: int) -> nn.Sequential:
    """Depthwise 3x3 + pointwise 1x1, BN, ReLU. Cheap in parameters."""
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class Neck(nn.Module):
    """FPN-lite: 1x1 laterals to C channels, top-down upsample+add down to stride 4."""

    def __init__(self, in_chs, ch):
        super().__init__()
        self.lat = nn.ModuleList([nn.Sequential(nn.Conv2d(c, ch, 1, bias=False),
                                                nn.BatchNorm2d(ch), nn.ReLU(inplace=True))
                                  for c in in_chs])
        self.smooth = nn.ModuleList([dw_sep(ch, ch) for _ in in_chs[:-1]])

    def forward(self, feats):
        x = self.lat[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            lat = self.lat[i](feats[i])
            x = F.interpolate(x, size=lat.shape[-2:], mode="nearest") + lat
            x = self.smooth[i](x)
        return x


class Head(nn.Module):
    def __init__(self, ch, out, bias=0.0):
        super().__init__()
        self.body = dw_sep(ch, ch)
        self.out = nn.Conv2d(ch, out, 1)
        nn.init.constant_(self.out.bias, bias)

    def forward(self, x):
        return self.out(self.body(x))


class VehicleDet(nn.Module):
    def __init__(self, backbone="mobilenetv3_small_050", pretrained=True,
                 out_indices=(1, 2, 3, 4), neck_ch=48, head_ch=48):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained,
                                          features_only=True, out_indices=out_indices)
        red = self.backbone.feature_info.reduction()
        assert red[0] == 4, f"first feature must be stride 4, got {red}"
        self.neck = Neck(self.backbone.feature_info.channels(), neck_ch)
        self.pre = nn.Identity() if neck_ch == head_ch else nn.Conv2d(neck_ch, head_ch, 1)
        prior = 0.01
        self.hm = Head(head_ch, 1, bias=-math.log((1 - prior) / prior))
        self.wh = Head(head_ch, 2)
        self.off = Head(head_ch, 2)
        # ImageNet normalisation lives inside the model, so callers pass 0..1 RGB.
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        f = self.pre(self.neck(self.backbone(x)))
        return {"hm": self.hm(f), "wh": self.wh(f), "off": self.off(f)}


def build_model(cfg):
    return VehicleDet(cfg.backbone, cfg.pretrained, cfg.out_indices, cfg.neck_ch, cfg.head_ch)


def param_report(model) -> tuple[int, dict]:
    total = sum(p.numel() for p in model.parameters())
    parts = {name: sum(p.numel() for p in mod.parameters())
             for name, mod in model.named_children()}
    return total, parts


def check_budget(model, cfg) -> int:
    total, parts = param_report(model)
    lines = [f"  {k:<10s} {v:>9,d}" for k, v in parts.items()]
    print("Parameter count:\n" + "\n".join(lines) + f"\n  {'TOTAL':<10s} {total:>9,d}"
          f"  (budget {cfg.max_params:,d})")
    if total >= cfg.max_params:
        raise SystemExit(f"Model has {total:,d} parameters, budget is < {cfg.max_params:,d}. "
                         "Reduce neck_ch/head_ch first, then backbone width.")
    return total
