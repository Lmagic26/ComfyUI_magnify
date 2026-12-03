# -*- coding: utf-8 -*-
"""ComfyUI_magnify 自检（用 ComfyUI 自带 python 跑：有 torch）。

    python tests\\test_core.py

覆盖：包加载方式（模拟 ComfyUI 的 spec_from_file_location）、几何/覆盖/块尺寸、
尺寸驱动与倍率驱动两条链路、羽化 vs 平均 vs 硬拼、预览、各预设与预算加密。
"""

import importlib.util
import json
import math
import os
import sys

import torch

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG)

import magnify_core as core   # noqa: E402

FAIL = []


def check(cond, msg):
    if not cond:
        FAIL.append(msg)
        print("  [FAIL] " + msg)
    return cond


def psnr(a, b):
    mse = float(((a.float() - b.float()) ** 2).mean())
    return 99.0 if mse <= 1e-12 else 10 * math.log10(1.0 / mse)


def make_image(w, h):
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                            torch.arange(w, dtype=torch.float32), indexing="ij")
    img = torch.zeros(h, w, 3)
    rad = torch.sqrt((xx - w * 0.5) ** 2 + (yy - h * 0.5) ** 2) / math.hypot(w * 0.5, h * 0.5)
    img[..., :] = (0.5 + 0.45 * rad)[..., None]
    chk = ((xx // 16 + yy // 16) % 2)
    img[..., 0] = img[..., 0] * 0.55 + chk * 0.45
    stripe = 0.5 + 0.5 * torch.sin((xx * 0.9 + yy * 1.7) * 0.6)
    img[..., 1] = img[..., 1] * 0.4 + stripe * 0.6
    img[..., 2] = img[..., 2] * 0.3 + (xx / w) * 0.7
    return torch.clamp(img, 0, 1)[None]


# ================================================================ 1. 包加载
def test_loader():
    print("[1] 模拟 ComfyUI 的加载方式（spec_from_file_location -> __init__.py）")
    # 关键：把包目录从 sys.path 里摘掉，并清掉缓存，模拟 ComfyUI 只按文件路径加载、
    # 不把 custom_nodes/<pack> 放进 sys.path 的真实情形。绝对 import 会在这里炸。
    saved = list(sys.path)
    hidden = os.path.abspath(PKG)
    sys.path[:] = [p for p in sys.path if os.path.abspath(p or ".") != hidden]
    sys.modules.pop("magnify_core", None)
    sys.modules.pop("nodes", None)
    try:
        spec = importlib.util.spec_from_file_location(
            "ComfyUI_magnify", os.path.join(PKG, "__init__.py"))
        mod = importlib.util.module_from_spec(spec)
        sys.modules["ComfyUI_magnify"] = mod
        spec.loader.exec_module(mod)
    finally:
        sys.path[:] = saved
        sys.modules.pop("magnify_core", None)   # 后面几个用例用 sys.path 里的干净副本

    check(hasattr(mod, "NODE_CLASS_MAPPINGS"), "包缺少 NODE_CLASS_MAPPINGS")
    check(set(mod.NODE_CLASS_MAPPINGS) == {"MagnifyTile", "MagnifyMerge", "MagnifyTeLoop"},
          "NODE_CLASS_MAPPINGS 内容不对: %s" % list(mod.NODE_CLASS_MAPPINGS))
    check(set(mod.NODE_DISPLAY_NAME_MAPPINGS) == set(mod.NODE_CLASS_MAPPINGS),
          "DISPLAY_NAME 与 CLASS 不对应")
    for name, cls in mod.NODE_CLASS_MAPPINGS.items():
        it = cls.INPUT_TYPES()
        check("required" in it, "%s 缺少 required" % name)
        check(len(cls.RETURN_TYPES) == len(cls.RETURN_NAMES),
              "%s RETURN_TYPES 与 RETURN_NAMES 数量不一致" % name)
        check(cls.CATEGORY, "%s 缺少 CATEGORY" % name)
        print("     %-12s 输入(required) %-2d  optional %-2d  输出 %d  类别 %s" % (
            name, len(it["required"]), len(it.get("optional", {})),
            len(cls.RETURN_TYPES), cls.CATEGORY))
    return mod


# ================================================================ 2. 几何
def test_geometry():
    print("[2] 几何：块尺寸恒定 / 覆盖 / 越界 / 重叠")
    cases = [(1920, 1080, 2.0, "auto"), (1920, 1080, 4.0, "auto"),
             (1024, 1024, 4.0, "auto"), (3840, 2160, 4.0, "auto"),
             (1080, 1920, 2.0, "auto"), (3240, 1080, 2.0, "auto"),
             (800, 450, 3.0, "3x3"), (4096, 4096, 2.0, "4x1")]
    for w, h, s, pre in cases:
        p = core.plan_tiles(w, h, scale=s, preset=pre, tolerance=0.10, overlap=64,
                            supersample=0.20, multiple_of=16, max_tile_mp=4.0,
                            max_tile_edge=2560, min_tile_src=192)
        cov = torch.zeros(p["out_h"], p["out_w"], dtype=torch.int32)
        for (cx, cy, cw, ch) in p["canvas_rects"]:
            check(cw > 0 and ch > 0, "空块 %r" % ((cx, cy, cw, ch),))
            check(cx >= 0 and cy >= 0 and cx + cw <= p["out_w"] and cy + ch <= p["out_h"],
                  "块越界 %r in %dx%d" % ((cx, cy, cw, ch), p["out_w"], p["out_h"]))
            cov[cy:cy + ch, cx:cx + cw] += 1
        for (sx, sy, sw, sh) in p["src_rects"]:
            check(sx >= 0 and sy >= 0 and sx + sw <= w and sy + sh <= h,
                  "原图块越界 %r in %dx%d" % ((sx, sy, sw, sh), w, h))
        check(len({(r[2], r[3]) for r in p["src_rects"]}) == 1,
              "原图块尺寸不恒定 %s" % (p["src_rects"][:3],))
        check(int(cov.min()) >= 1, "%dx%d@%g 存在未覆盖像素" % (w, h, s))
        check(p["n_tiles"] == p["cols"] * p["rows"], "块数不一致")
        print("     %4dx%-4d @%.1f %-4s -> %-4s %dx%d=%2d块 块(原图)%dx%d 块(画布)%dx%d "
              "R=%d %.2fMP 覆盖%d~%d" % (
                  w, h, s, pre, p["pattern"], p["cols"], p["rows"], p["n_tiles"],
                  p["tile_w"], p["tile_h"], p["tile_cw"], p["tile_ch"],
                  p["resolution"], p["render_mp"], int(cov.min()), int(cov.max())))


# ================================================================ 2b. 块数上限
def test_max_tiles():
    print("[2b] 块数上限 max_tiles：预算不够时宁可超标也不加块")
    a = core.plan_tiles(1920, 1080, scale=4.0, max_tile_mp=2.0, max_tile_edge=1600)
    b = core.plan_tiles(1920, 1080, scale=4.0, max_tile_mp=2.0, max_tile_edge=1600,
                        max_tiles=60)
    for p in (a, b):
        check(p["n_tiles"] <= p["max_tiles"], "块数 %d 超过上限 %d" % (
            p["n_tiles"], p["max_tiles"]))
    print("     上限 9  -> %dx%d=%d 块  R=%d  %.2f MP  ⚠ %s" % (
        a["cols"], a["rows"], a["n_tiles"], a["resolution"], a["render_mp"],
        a["warnings"][0] if a["warnings"] else "-"))
    print("     上限 60 -> %dx%d=%d 块  R=%d  %.2f MP" % (
        b["cols"], b["rows"], b["n_tiles"], b["resolution"], b["render_mp"]))
    check(a["n_tiles"] == 6, "上限 9 时应停在 6 块，实际 %d" % a["n_tiles"])
    check(a["render_mp"] > 2.0, "上限 9 时应如实报告超预算")
    check(b["n_tiles"] == 54 and b["render_mp"] <= 2.0,
          "上限 60 时应收敛到 54 块且不超预算")


# ================================================================ 3. 尺寸驱动链路
def test_size_mode():
    print("[3] 尺寸驱动链路（SeedVR2）：原图切块 -> 假模型渲染到 R -> 羽化合成")
    img = make_image(800, 450)
    p = core.plan_tiles(800, 450, scale=4.0, preset="auto", tolerance=0.10,
                        overlap=64, supersample=0.20, multiple_of=16,
                        max_tile_mp=64.0, max_tile_edge=16384, min_tile_src=32)
    tiles = core.split_tiles(img, p)
    check(len({tuple(t.shape) for t in tiles}) == 1, "分块尺寸不恒定，无法 stack")
    check(all(t.shape[0] == p["input_h"] and t.shape[1] == p["input_w"] for t in tiles),
          "分块尺寸与 input_w/h 不一致")
    batch = torch.stack(tiles, 0)
    print("     分块 batch = %s  (原图块 %dx%d, 模型输入 %dx%d)" % (
        tuple(batch.shape), p["tile_w"], p["tile_h"], p["input_w"], p["input_h"]))

    # 假模型：把每块渲染到 R（保持长宽比），再由 Merge 对齐回画布矩形
    up = [core.resize_tile(t, p["R_long"], p["R_short"], "bicubic") for t in batch]
    merged = core.merge_tiles(up, p, blend="feather")
    ref = core.resize_tile(img[0], p["out_w"], p["out_h"], "bicubic")
    print("     R=%d/%d  PSNR(分块合成 vs 整图一次放大) = %.2f dB" % (
        p["R_long"], p["R_short"], psnr(merged, ref)))
    check(merged.shape[:2] == (p["out_h"], p["out_w"]), "合成尺寸不等于画布")

    # 几何：把理想画布切块再合成，应当几乎恒等
    # 注意参照图要 clamp：bicubic 放大在原图高光处会有过冲（ideal 里有 1.014 这种值），
    # 而 merge_tiles 按图像张量约定输出 [0,1]，不 clamp 就会把这部分算成误差。
    ideal = core.resize_tile(img[0], p["out_w"], p["out_h"], "bicubic").clamp(0.0, 1.0)
    geo = core.merge_tiles([ideal[cy:cy + ch, cx:cx + cw]
                            for (cx, cy, cw, ch) in p["canvas_rects"]], p)
    err = float((geo - ideal).abs().max())
    print("     几何恒等误差 max|err| = %.3e" % err)
    check(err < 1e-5, "几何恒等误差过大 %.3e" % err)

    # 归一化：全 1 块不应被压暗
    ones = core.merge_tiles([torch.ones(ch, cw, 1) for (cx, cy, cw, ch) in p["canvas_rects"]], p)
    dev = float((ones - 1.0).abs().max())
    print("     权重归一偏差 = %.3e" % dev)
    check(dev < 1e-6, "权重未归一 %.3e" % dev)

    # 羽化 vs 平均 vs 硬拼（模拟模型块间亮度不一致，块用模型真实输出尺寸）
    g = torch.linspace(0.92, 1.08, len(tiles)).view(-1, 1, 1, 1)
    biased = [t * float(g[i]) for i, t in enumerate(up)]
    outs = {}
    for mode in ("feather", "average", "hard"):
        m = core.merge_tiles(biased, p, blend=mode)
        E = (m - ref.clamp(0.0, 1.0)).mean(2)
        vals = [float(torch.diff(E[:, xx - 1:xx + 2], dim=1).abs().mean())
                for xx in [r[0] for r in p["canvas_rects"][1:]]
                if 1 <= xx < p["out_w"] - 1]
        outs[mode] = sum(vals) / len(vals) if vals else 0.0
    print("     块间 ±8%% 亮度差时的接缝台阶: 羽化=%.5f 平均=%.5f 硬拼=%.5f" % (
        outs["feather"], outs["average"], outs["hard"]))
    check(outs["feather"] < 0.3 * outs["hard"], "羽化没有明显优于硬拼")
    check(outs["feather"] <= outs["average"] + 1e-9, "羽化不如直接平均")


# ================================================================ 4. 倍率驱动链路
def test_scale_mode():
    print("[4] 倍率驱动链路（VOSR2/ESRGAN）：模型输入 = 画布块×(1+超采)/倍率")
    img = make_image(640, 360)
    p = core.plan_tiles(640, 360, scale=4.0, preset="auto", tolerance=0.10,
                        overlap=64, supersample=0.20, multiple_of=16,
                        max_tile_mp=64.0, max_tile_edge=16384, min_tile_src=32,
                        model_mode="scale", model_scale=2)
    tiles = core.split_tiles(img, p)
    check(len({tuple(t.shape) for t in tiles}) == 1, "scale 模式分块尺寸不恒定")
    ms = p["model_scale"]
    up = [core.resize_tile(t, t.shape[1] * ms, t.shape[0] * ms, "bicubic") for t in tiles]
    merged = core.merge_tiles(up, p)
    ref = core.resize_tile(img[0], p["out_w"], p["out_h"], "bicubic")
    print("     模型输入 %dx%d ×%d -> 合成 %dx%d  PSNR=%.2f dB" % (
        p["input_w"], p["input_h"], ms, merged.shape[1], merged.shape[0], psnr(merged, ref)))
    check(p["resolution"] == 0, "scale 模式不应给出 resolution")
    check(merged.shape[:2] == (p["out_h"], p["out_w"]), "scale 模式合成尺寸不对")


# ================================================================ 5. 节点层
def test_nodes(mod):
    print("[5] 节点层：直接调用 run()")
    Tile = mod.NODE_CLASS_MAPPINGS["MagnifyTile"]()
    Merge = mod.NODE_CLASS_MAPPINGS["MagnifyMerge"]()
    img = make_image(900, 506)

    r = Tile.run(image=img, tiling=True, scale=4.0, grid_preset="auto", tolerance=0.10,
                 overlap=64, supersample=0.20, multiple_of=16, max_tile_mp=4.0,
                 max_tile_edge=2560, max_tiles=9, min_tile_src=192, model_mode="size",
                 model_scale=4, resize_method="bicubic", preview=True)
    res = r["result"]
    tiles, plan, R = res[0], res[1], res[2]
    check(len(res) == 13, "Tile 输出数量应为 13，实际 %d" % len(res))
    check("preview" not in Tile.RETURN_NAMES, "preview 不应再作为输出槽位")
    # ui 里塞张量会让 /history 序列化失败（前端断连），这里直接当回归测试
    try:
        json.dumps(r["ui"])
    except TypeError as e:
        check(False, "ui 不可 JSON 序列化（会导致前端断连）: %s" % e)
    check(len(r["ui"].get("images", [])) == 1, "preview=True 时应给出一张预览图")
    print("     Tile: image=%s R=%d/%d grid=%dx%d out=%dx%d preview_ui=%s" % (
        tuple(tiles.shape), res[2], res[3], plan["cols"], plan["rows"], plan["out_w"],
        plan["out_h"], r["ui"]["images"][0]["filename"]))
    print("     info:\n" + "\n".join("       " + ln for ln in res[12].splitlines()))
    check(res[3] >= res[2], "resolution_long 应不小于 resolution")

    # preview=False：不渲染、不写 temp、info 里留痕
    r2 = Tile.run(image=img, tiling=True, scale=4.0, grid_preset="auto", tolerance=0.10,
                  overlap=64, supersample=0.20, multiple_of=16, max_tile_mp=4.0,
                  max_tile_edge=2560, max_tiles=9, min_tile_src=192, model_mode="size",
                  model_scale=4, resize_method="bicubic", preview=False)
    check("images" not in r2["ui"], "preview=False 时不应输出预览图")
    check("preview = false" in r2["result"][12], "preview=False 时 info 应说明")
    print("     preview=False -> ui=%s" % list(r2["ui"].keys()))

    up = torch.stack([core.resize_tile(t, plan["R_long"], plan["R_short"], "bicubic")
                      for t in tiles], 0)
    m = Merge.run(image=up, plan=plan, blend="feather", feather_power=1.0,
                  color_match="off", auto_crop=True)
    out = m["result"][0]
    check(out.shape[:3] == (1, plan["out_h"], plan["out_w"]), "Merge 输出尺寸不对")
    print("     Merge: %s  %s" % (tuple(out.shape), m["result"][1].splitlines()[0]))

    # 模型多吐黑边（SeedVR2 DivisiblePad）时 auto_crop 要能救回来
    padded = torch.stack([torch.nn.functional.pad(
        core.resize_tile(t, plan["R_long"], plan["R_short"], "bicubic").movedim(-1, 0)[None],
        (0, 13, 0, 5)).squeeze(0).movedim(0, -1) for t in tiles], 0)
    m2 = Merge.run(image=padded, plan=plan, auto_crop=True)
    print("     补边 13x5 后 auto_crop 合成 %s" % (tuple(m2["result"][0].shape),))
    check(m2["result"][0].shape[:3] == (1, plan["out_h"], plan["out_w"]),
          "auto_crop 未能救回补边输出")

    # 块数不足要给出明确错误
    try:
        Merge.run(image=up[:2], plan=plan)
        check(False, "块数不足时没有报错")
    except ValueError as e:
        print("     块数不足时报错正常: %s" % str(e).split("。")[0])


# ================================================================ 5b. 直通
def test_passthrough(mod):
    print("[5b] tiling=false：整图直通")
    Tile = mod.NODE_CLASS_MAPPINGS["MagnifyTile"]()
    Merge = mod.NODE_CLASS_MAPPINGS["MagnifyMerge"]()
    img = make_image(900, 506)
    kw = dict(scale=2.0, grid_preset="auto", tolerance=0.10, overlap=64,
              supersample=0.20, multiple_of=16, max_tile_mp=4.0, max_tile_edge=2560,
              max_tiles=9, min_tile_src=192, model_mode="size", model_scale=4,
              resize_method="bicubic", preview=False)

    r = Tile.run(image=img, tiling=False, **kw)
    tiles, plan = r["result"][0], r["result"][1]
    check(tiles.shape[0] == 1, "tiling=false 应只有 1 块，实际 %d" % tiles.shape[0])
    check(plan.get("passthrough") is True, "plan 应带 passthrough 标记")
    check(abs(plan["out_w"] - 1800) <= 4 and abs(plan["out_h"] - 1012) <= 4,
          "画布尺寸应为 2× 原图（对齐到 8），实际 %dx%d" % (plan["out_w"], plan["out_h"]))
    check(torch.equal(tiles[0].clamp(0, 1), img[0].clamp(0, 1)),
          "tiling=false 时输出块应与输入逐像素相同（零重采样）")
    check("tiling = false" in r["result"][12], "info 应写明 tiling = false")
    print("     out=%dx%d R=%d/%d 单块 %.2f MP" % (
        plan["out_w"], plan["out_h"], r["result"][2], r["result"][3],
        plan["render_mp"]))

    # 模型随便放大成什么尺寸，Merge 都应原样输出（不裁不拼）
    fake = torch.stack([core.resize_tile(tiles[0], 1440, 810, "bicubic")], 0)
    m = Merge.run(image=fake, plan=plan)
    out = m["result"][0]
    check(tuple(out.shape) == (1, 810, 1440, 3),
          "直通时 Merge 不应改变尺寸，实际 %s" % (tuple(out.shape),))
    check("passthrough" in m["result"][1], "直通时 Merge 的 info 应写明 passthrough")
    print("     Merge 直通: %s  %s" % (tuple(out.shape), m["result"][1].splitlines()[0]))

    # 想放大整图时，R 仍然按"一张图"给（尺寸驱动模型照样能超采）
    r3 = Tile.run(image=img, tiling=False, **kw)
    base = min(900, 506) * 2.0
    check(r3["result"][2] >= base, "直通时 R 至少要覆盖整图画布短边")


# ================================================================ 6. 出图
PHOTO = r"D:\ComfyUI-aki-v3\ComfyUI\input\_11A3471.jpg"


def load_photo(short=506):
    """有 ComfyUI 自带样图就用它，否则退回合成图。"""
    from PIL import Image
    if os.path.isfile(PHOTO):
        im = Image.open(PHOTO).convert("RGB")
        im = im.crop((0, 0, im.width, int(im.width * 9 / 16)) if im.width * 9 / 16 < im.height
                     else (int((im.width - im.height * 16 / 9) / 2), 0,
                           int((im.width + im.height * 16 / 9) / 2), im.height))
        im = im.resize((512, 2 * short), Image.LANCZOS).resize(
            (2 * short, short), Image.LANCZOS)
        import numpy as np
        return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0)[None]
    return make_image(2 * short, short)


def test_artifacts(mod):
    print("[6] 出图：预览 + 真实照片链路")
    from PIL import Image
    import numpy as np
    outdir = os.path.join(PKG, "proto", "out")
    os.makedirs(outdir, exist_ok=True)
    Tile = mod.NODE_CLASS_MAPPINGS["MagnifyTile"]()
    Merge = mod.NODE_CLASS_MAPPINGS["MagnifyMerge"]()

    img = load_photo(506)
    print("     输入 %dx%d" % (img.shape[2], img.shape[1]))
    r = Tile.run(image=img, tiling=True, scale=4.0, grid_preset="auto", tolerance=0.10, overlap=64,
                 supersample=0.20, multiple_of=16, max_tile_mp=4.0, max_tile_edge=2560,
                 max_tiles=9, min_tile_src=192, model_mode="size", model_scale=4,
                 resize_method="bicubic", preview=False)
    tiles, plan, R = r["result"][0], r["result"][1], r["result"][2]
    prev = core.render_preview(img, plan)
    arr = (prev[0].numpy() * 255 + 0.5).astype("uint8")
    Image.fromarray(arr).save(os.path.join(outdir, "node_preview.png"))
    print("     写 %s  %s" % (os.path.join(outdir, "node_preview.png"), arr.shape))

    up = torch.stack([core.resize_tile(t, plan["R_long"], plan["R_short"], "bicubic")
                      for t in tiles], 0)
    out = Merge.run(image=up, plan=plan)["result"][0]
    ref = core.resize_tile(img[0], plan["out_w"], plan["out_h"], "bicubic").clamp(0, 1)
    print("     合成 %dx%d  PSNR=%.2f dB" % (out.shape[2], out.shape[1], psnr(out[0], ref)))
    arr = (out[0].numpy() * 255 + 0.5).astype("uint8")
    Image.fromarray(arr).save(os.path.join(outdir, "node_photo.png"))
    print("     写 %s  %s" % (os.path.join(outdir, "node_photo.png"), arr.shape))


# ================================================================ main
if __name__ == "__main__":
    mod = test_loader()
    test_geometry()
    test_max_tiles()
    test_size_mode()
    test_scale_mode()
    test_nodes(mod)
    test_passthrough(mod)
    test_artifacts(mod)
    print()
    if FAIL:
        print("FAILED %d 项:" % len(FAIL))
        for f in FAIL:
            print("  - " + f)
        sys.exit(1)
    print("ALL PASS")
