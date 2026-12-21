"""Shared definitions for the laptop and the Jetson: input shape, classes,
letterbox and box decoding. Torch only (no Ultralytics), so the board can
import it inside the lpcv container.

Every accuracy and latency number in the project goes through `letterbox`
below, on the laptop (CPU or CUDA) and on the board (CUDA), so all rows use
the same preprocessing:

  r = min(H / h0, W / w0)                 scale up or down, keep aspect ratio
  resize to (round(h0 r), round(w0 r))    bilinear, align_corners=False
  pad to H x W with value 114, centred    Ultralytics' LetterBox rounding
  RGB, float32, divided by 255

A 1920 x 1080 camera frame maps exactly onto 1024 x 576 (r = 0.5333, no pad).
"""
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]          # project root

IN_H, IN_W = 576, 1024                              # engine input, 16:9
CAM_H, CAM_W = 1080, 1920                           # camera frame
PAD_VALUE = 114

# VisDrone2019-DET classes 1..10, in Ultralytics' order (class index = id - 1).
NAMES = ["pedestrian", "people", "bicycle", "car", "van", "truck",
         "tricycle", "awning-tricycle", "bus", "motor"]


def letterbox_params(h0, w0, H=IN_H, W=IN_W):
    """Scale and padding offsets, with Ultralytics' LetterBox rounding."""
    r = min(H / h0, W / w0)
    nw, nh = int(round(w0 * r)), int(round(h0 * r))
    dw, dh = (W - nw) / 2, (H - nh) / 2
    top, left = int(round(dh - 0.1)), int(round(dw - 0.1))
    return r, nh, nw, top, left


def letterbox(img_hwc_u8, out=None, H=IN_H, W=IN_W):
    """(h0, w0, 3) uint8 RGB tensor on any device -> (1, 3, H, W) in [0, 1].

    Writes into `out` (any float dtype, e.g. the engine's input buffer) if
    given. Returns (out, (r, top, left)) for mapping boxes back."""
    h0, w0 = img_hwc_u8.shape[:2]
    r, nh, nw, top, left = letterbox_params(h0, w0, H, W)
    x = img_hwc_u8.permute(2, 0, 1).unsqueeze(0).float()
    if (nh, nw) != (h0, w0):
        x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False)
    x = x.mul_(1.0 / 255.0)
    if out is None:
        out = torch.empty((1, 3, H, W), dtype=torch.float32, device=img_hwc_u8.device)
    if (nh, nw) != (H, W):
        out.fill_(PAD_VALUE / 255.0)
        out[:, :, top:top + nh, left:left + nw] = x
    else:
        out.copy_(x)
    return out, (r, top, left)


def decode(dets, r, top, left, h0, w0, conf):
    """End-to-end head output (300, 6) [x1, y1, x2, y2, score, cls] in
    letterboxed pixels -> boxes in original-image pixels, filtered by score.
    Works on CPU tensors; returns (xyxy float32 (n, 4), score (n,), cls (n,))."""
    d = dets[dets[:, 4] >= conf]
    xyxy = d[:, :4].clone()
    xyxy[:, [0, 2]] -= left
    xyxy[:, [1, 3]] -= top
    xyxy /= r
    xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clamp_(0, w0)
    xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clamp_(0, h0)
    return xyxy, d[:, 4], d[:, 5].long()


def to_coco(image_id, xyxy, score, cls):
    """COCO-format detections; category_id = class index + 1."""
    out = []
    for (x1, y1, x2, y2), s, c in zip(xyxy.tolist(), score.tolist(), cls.tolist()):
        out.append({"image_id": image_id, "category_id": int(c) + 1,
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(float(s), 5)})
    return out


def load_rgb(path):
    """Image file -> (h, w, 3) uint8 RGB CPU tensor (PIL, available on both machines)."""
    import numpy as np
    from PIL import Image
    with Image.open(path) as im:
        return torch.from_numpy(np.asarray(im.convert("RGB")).copy())
