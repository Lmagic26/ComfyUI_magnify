# -*- coding: utf-8 -*-
"""预算/分块计划速查表：给定尺寸、倍率、显存预算，打印实际会怎么切。

    python tools\\plan_table.py                       # 默认几组常见尺寸 × 两档预算
    python tools\\plan_table.py 1920 1080 4 2.0        # 指定 宽 高 倍率 每块MP
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import magnify_core as core      # noqa: E402

DEFAULT = [(1920, 1080, 4.0), (1920, 1080, 2.0), (3840, 2160, 2.0),
           (1024, 1024, 4.0), (1080, 1920, 2.0), (3240, 1080, 2.0)]
BUDGETS = [(4.0, 2560, "4 MP / 长边 2560"), (2.0, 1600, "2 MP / 长边 1600（6 GB 卡）")]


def show(w, h, s, mp, edge, max_tiles=9):
    p = core.plan_tiles(w, h, scale=s, preset="auto", tolerance=0.10, overlap=64,
                        supersample=0.20, multiple_of=16, max_tile_mp=mp,
                        max_tile_edge=edge, min_tile_src=192, max_tiles=max_tiles)
    print("  %4d×%-4d @%.1f  ->  %-4s %d×%d=%2d 块   原图块 %3d×%-3d  R=%4d "
          "(每块 %.2f MP)  输出 %d×%d = %.1f MP"
          % (w, h, s, p["pattern"], p["cols"], p["rows"], p["n_tiles"], p["tile_w"],
             p["tile_h"], p["resolution"], p["render_mp"], p["out_w"], p["out_h"],
             p["out_w"] * p["out_h"] / 1e6))
    for wd in p["warnings"]:
        print("      ⚠ " + wd)


if __name__ == "__main__":
    if len(sys.argv) >= 5:
        show(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]),
             2560, int(sys.argv[5]) if len(sys.argv) >= 6 else 9)
    else:
        for mp, edge, label in BUDGETS:
            print("\n预算 %s" % label)
            for w, h, s in DEFAULT:
                show(w, h, s, mp, edge)
