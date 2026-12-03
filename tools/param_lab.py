# -*- coding: utf-8 -*-
"""参数敏感性实验台：同一张图，逐个改一个参数，看 plan 怎么变。

    python tools\\param_lab.py             # 用 1536x1024
    python tools\\param_lab.py 1920 1080
"""
import os
import sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG)
import magnify_core as core   # noqa: E402


def row(w, h, label, **kw):
    base = dict(scale=2.0, preset="auto", tolerance=0.10, overlap=64,
                supersample=0.20, multiple_of=16, max_tile_mp=4.0,
                max_tile_edge=2560, max_tiles=9, min_tile_src=192,
                model_mode="size", model_scale=4, resize_method="bicubic")
    base.update(kw)
    p = core.plan_tiles(w, h, **base)
    warn = " | ".join(w2.split("：")[0][:28] for w2 in p["warnings"])
    print("  %-26s %-5s %-6s 块%-9s R=%-5d %5.2f MP  输入块 %dx%d  %s"
          % (label, p["pattern"], "%.2fx" % p["scale"],
             "%dx%d=%d" % (p["cols"], p["rows"], p["n_tiles"]),
             p["resolution"], p["render_mp"], p["input_w"], p["input_h"],
             ("⚠ " + warn) if warn else ""))


def main():
    w = int(sys.argv[1]) if len(sys.argv) > 1 else 1536
    h = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    print("输入 %dx%d  (r=%.2f)" % (w, h, max(w, h) / float(min(w, h))))
    print("-- scale --")
    for s in (1.0, 2.0, 4.0, 8.0):
        row(w, h, "scale=%.1f" % s, scale=s)
    print("-- supersample（= 模型真实放大倍数 1+super）--")
    for sp in (0.0, 0.10, 0.20, 0.40, 0.80):
        row(w, h, "supersample=%.2f" % sp, supersample=sp)
    print("-- 显存预算 --")
    for mp, edge in ((8.0, 4096), (4.0, 2560), (2.0, 1600), (1.0, 1024)):
        row(w, h, "mp=%.1f edge=%d" % (mp, edge), max_tile_mp=mp, max_tile_edge=edge)
    print("-- 块数上限（4 倍，预算 2MP）--")
    for mt in (4, 9, 16, 24, 64):
        row(w, h, "scale=4 max_tiles=%d" % mt, scale=4.0, max_tile_mp=2.0,
            max_tile_edge=1600, max_tiles=mt)
    print("-- 对齐粒度 --")
    for mo in (8, 16, 32, 64):
        row(w, h, "multiple_of=%d" % mo, multiple_of=mo)
    print("-- 重叠（画布像素）--")
    for ov in (0, 32, 64, 128, 256):
        row(w, h, "overlap=%d" % ov, overlap=ov)
    print("-- 原图块下限 --")
    for mn in (64, 192, 512):
        row(w, h, "min_tile_src=%d" % mn, max_tile_mp=1.0, max_tile_edge=1024,
            min_tile_src=mn)
    print("-- 强制形态 --")
    for pre in ("1x4", "2x3", "3x3", "3x2", "4x1"):
        row(w, h, "preset=%s" % pre, preset=pre)
    print("-- 倍率驱动模式（VOSR2 scale=2）--")
    row(w, h, "model_mode=scale ms=2", model_mode="scale", model_scale=2)
    row(w, h, "model_mode=scale ms=4", model_mode="scale", model_scale=4)


if __name__ == "__main__":
    main()
