# -*- coding: utf-8 -*-
"""长宽比 -> 分块形态 的对照表（固定短边，扫描长宽比）。

    python tools\\aspect_probe.py [短边像素] [倍率]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import magnify_core as core      # noqa: E402

SHORT = int(sys.argv[1]) if len(sys.argv) > 1 else 1080
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
RATIOS = [1.0, 1.1, 1.2, 1.3, 1.5, 16 / 9, 2.0, 2.3, 2.4, 2.6, 3.0, 3.5, 4.0]

print("短边 %d，放大 %.1f 倍，容差 0.10，overlap 64，预算 4 MP / 长边 2560，块数上限 9"
      % (SHORT, SCALE))
print("%-6s %-6s %-9s %-13s %-8s %-7s %-6s" % (
    "长宽比", "形态", "网格", "块(原图)", "块长宽比", "R", "每块MP"))
for r in RATIOS:
    w = int(round(SHORT * r))
    p = core.plan_tiles(w, SHORT, scale=SCALE, tolerance=0.10, overlap=64,
                        supersample=0.20, multiple_of=16, max_tile_mp=4.0,
                        max_tile_edge=2560, min_tile_src=192, max_tiles=9)
    print("%-6.2f %-6s %-9s %-13s %-8.2f %-7d %-6.2f%s" % (
        r, p["pattern"], "%dx%d=%d" % (p["cols"], p["rows"], p["n_tiles"]),
        "%dx%d" % (p["tile_w"], p["tile_h"]),
        p["tile_w"] / float(p["tile_h"]), p["resolution"], p["render_mp"],
        "  ⚠ 超预算" if p["warnings"] else ""))
