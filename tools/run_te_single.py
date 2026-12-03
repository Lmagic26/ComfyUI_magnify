"""量 TE-Speed SeedVR2 集成节点"整图一次过"的速度（不分块），用来和逐块方案对比。

用法：
    python tools/run_te_single.py <图片名> <目标长边>

例：
    python tools/run_te_single.py magnify_probe_1536.png 3524   # 1536x1024 -> 约 8.28 MP
    python tools/run_te_single.py magnify_probe_1536.png 4100   # 约 11.2 MP
"""
import sys

import run_tespeed_probe as P


def main():
    img = sys.argv[1] if len(sys.argv) > 1 else "magnify_probe_1536.png"
    edge = int(sys.argv[2]) if len(sys.argv) > 2 else 3524
    P.IMG = img
    print("=== 整图一次过：%s  max_long_edge=%d" % (img, edge))
    e = P.run({"1": {"class_type": "LoadImage", "inputs": {"image": img}},
               "3": P.loader_node(),
               "4": P.up_node(["1", 0], edge),
               "5": P.build("SaveImage", {"images": ["4", 0],
                                          "filename_prefix": "te_single_%d" % edge})},
              "single%d" % edge)
    if e:
        print("   状态", e.get("status", {}).get("status_str"))


if __name__ == "__main__":
    main()
