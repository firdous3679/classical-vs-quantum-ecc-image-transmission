"""Concealment of lost 8x8 blocks (blocks the receiver does not trust).

Neighbours are the blocks that decoded on their own (never other concealed blocks), so the
result does not depend on the order in which blocks are filled.

rule="mean"   : fill the block with one grey level, the mean of the pixels of its decoded
                neighbour blocks (the up to 8 surrounding blocks); if none, the mean of all
                decoded pixels in the image; if nothing decoded, 128.
rule="interp" : fill each pixel by distance-weighted interpolation from the nearest edge pixels
                of the decoded 4-neighbours (weight 1/distance), the usual spatial concealment of
                video decoders; falls back to rule="mean" when no 4-neighbour decoded.

"Decoded" means the block is trusted by the receiver: in syntax-only detection, every block
that decoded; with checksum detection, only blocks that arrived intact (protected or error-free).
"""
from __future__ import annotations

import numpy as np

B = 8


def conceal(img: np.ndarray, ok: np.ndarray, rule: str = "mean") -> np.ndarray:
    h, w = img.shape
    gh, gw = h // B, w // B
    okg = ok.reshape(gh, gw)
    out = img.astype(np.float64).copy()
    src = img.astype(np.float64)
    blk = lambda r, c: src[r * B:(r + 1) * B, c * B:(c + 1) * B]
    for r, c in np.argwhere(~okg):
        n4 = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
              if 0 <= r + dr < gh and 0 <= c + dc < gw and okg[r + dr, c + dc]]
        if rule == "interp" and n4:
            acc = np.zeros((B, B)); wsum = np.zeros((B, B))
            ii, jj = np.mgrid[:B, :B]
            for (rr, cc) in n4:
                nb = blk(rr, cc)
                if rr < r:   edge, d = nb[-1, :][None, :].repeat(B, 0), ii + 1
                elif rr > r: edge, d = nb[0, :][None, :].repeat(B, 0), B - ii
                elif cc < c: edge, d = nb[:, -1][:, None].repeat(B, 1), jj + 1
                else:        edge, d = nb[:, 0][:, None].repeat(B, 1), B - jj
                acc += edge / d; wsum += 1.0 / d
            out[r * B:(r + 1) * B, c * B:(c + 1) * B] = acc / wsum
            continue
        if rule not in ("mean", "interp"):
            raise ValueError(rule)
        nbrs = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                if (dr or dc) and 0 <= r + dr < gh and 0 <= c + dc < gw and okg[r + dr, c + dc]]
        if nbrs:
            v = np.mean([blk(rr, cc).mean() for rr, cc in nbrs])
        elif okg.any():
            v = np.mean([blk(rr, cc).mean() for rr, cc in np.argwhere(okg)])
        else:
            v = 128.0
        out[r * B:(r + 1) * B, c * B:(c + 1) * B] = v
    return np.clip(np.round(out), 0, 255).astype(np.uint8)
