# -*- coding: utf-8 -*-
"""块数对拼接质量的影响：同一张图，分别用 6 块 / 24 块 / 54 块合成，
量接缝台阶（模拟每块模型输出有 ±8% 亮度不一致）与整体 PSNR。

    python tools\\tilecount_probe.py [图片路径]
"""
import os
import sys

import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import magnify_core as core      # noqa: E402

PHOTO = r"D:\ComfyUI-aki-v3\ComfyUI\input\_11A3471.jpg"


def load(path, w, h):
    im = Image.open(path).convert("RGB")
    im = im.resize((w, h), Image.LANCZOS)
    x = torch.from_numpy(
        __import__("numpy").asarray(im, dtype="float32") / 255.0).unsqueeze(0)
    return x


def seam_step(merged, ref, plan):
    """接缝台阶：误差图在块边界处的相邻差，越小越好。"""
    E = (merged - ref).abs().mean(2)
    vals = []
    for x0, y0, cw, ch in plan["canvas_rects"][1:]:
        if 1 <= x0 < plan["out_w"] - 1:
            vals.append(float(torch.diff(E[:, x0 - 1:x0 + 2], dim=1).abs().mean()))
        if 1 <= y0 < plan["out_h"] - 1:
            vals.append(float(torch.diff(E[y0 - 1:y0 + 2, :], dim=0).abs().mean()))
    return sum(vals) / len(vals) if vals else 0.0


def psnr(a, b):
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse <= 1e-12 else -10.0 * torch.log10(torch.tensor(mse))


def run(img, max_tiles, scale=4.0):
    p = core.plan_tiles(img.shape[2], img.shape[1], scale=scale, preset="auto",
                        tolerance=0.10, overlap=64, supersample=0.20,
                        multiple_of=16, max_tile_mp=2.0, max_tile_edge=1600,
                        min_tile_src=32, max_tiles=max_tiles)
    tiles = core.split_tiles(img, p)
    # "理想模型"：每块精确渲染到自己的画布矩形
    up = [core.resize_tile(t, cw, ch, "bicubic")
          for t, (x0, y0, cw, ch) in zip(tiles, p["canvas_rects"])]
    # 模拟每块模型输出的亮度不完全一致
    biased = [t * (1.0 + 0.08 * (1 if i % 2 == 0 else -1))
              for i, t in enumerate(up)]
    ref = core.resize_tile(img[0], p["out_w"], p["out_h"], "bicubic")
    clean = core.merge_tiles(up, p, blend="feather")
    dirty = core.merge_tiles(biased, p, blend="feather")
    return p, psnr(clean, ref), seam_step(dirty, ref, p)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else PHOTO
    img = load(path, 1920, 1080)
    print("图 %s -> 1920x1080，放大 4 倍（7680x4320）" % os.path.basename(path))
    print("%-8s %-10s %-12s %-10s %-10s %s" % ("块数上限", "网格", "块(原图)", "R", "PSNR", "接缝台阶"))
    for mt in (9, 24, 60):
        p, q, s = run(img, mt)
        print("%-10d %-10s %-12s %-10d %-10.2f %.5f" % (
            mt, "%dx%d=%d" % (p["cols"], p["rows"], p["n_tiles"]),
            "%dx%d" % (p["tile_w"], p["tile_h"]), p["resolution"], q, s))
