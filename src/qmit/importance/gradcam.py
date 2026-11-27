"""Grad-CAM for the SENDER model only.

Grad-CAM in plain words: look at the last feature grid of the network, ask
"which grid cells, if they grew stronger, would raise the score of the chosen
class?", and weight each cell by that. For the block-aligned ResNet-18 the grid
has one cell per 8x8 image block (8x8 cells at 64 px, 16x16 at 128 px).

The evaluator must never be passed here: building importance maps from the
judge would let the method protect exactly what its own judge looks at.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..models.nets import sender_cam_layer


class SenderGradCAM:
    def __init__(self, model: torch.nn.Module, role: str):
        if role != "sender":
            raise ValueError("Grad-CAM is only computed from the sender model")
        self.model = model.eval()
        self.layer = sender_cam_layer(model)
        self._acts = None
        self._grads = None
        self.layer.register_forward_hook(self._fwd)

    def _fwd(self, _m, _i, out):
        self._acts = out
        if out.requires_grad:
            out.register_hook(lambda g: setattr(self, "_grads", g))

    def __call__(self, x: torch.Tensor, target: torch.Tensor | None = None, out_size: int | None = None):
        """Return (cam at grid resolution (N,h,w), cam upsampled to out_size or None, target, probs)."""
        with torch.enable_grad():
            logits = self.model(x)
            if target is None:
                target = logits.argmax(1)
            self.model.zero_grad(set_to_none=True)
            logits.gather(1, target[:, None]).sum().backward()
        w = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self._acts).sum(1)).detach()
        up = None
        if out_size is not None:
            up = F.interpolate(cam[:, None], size=(out_size, out_size), mode="bilinear",
                               align_corners=False)[:, 0]
        return cam, up, target.detach(), torch.softmax(logits.detach(), 1)


def gradcam_batched(model, role, x: torch.Tensor, out_size: int, batch: int = 64, target=None):
    gc = SenderGradCAM(model, role)
    cams, ups, tg, pr = [], [], [], []
    for i in range(0, len(x), batch):
        t = None if target is None else target[i:i + batch]
        c, u, t2, p = gc(x[i:i + batch], t, out_size)
        cams.append(c.cpu()); ups.append(u.cpu()); tg.append(t2.cpu()); pr.append(p.cpu())
    return torch.cat(cams), torch.cat(ups), torch.cat(tg), torch.cat(pr)
