# -*- coding: utf-8 -*-
"""生成 loop 版示例工作流：LoadImage -> MagnifyTile -> Magnify TE Loop -> MagnifyMerge -> SaveImage

槽位顺序从运行中的 ComfyUI /object_info 读（TE 节点是编译产物，必须问服务）。
用法：python tools\\make_example_loop.py [--check]
      （默认写到 examples\\magnify_te_loop.json，HOST 可用 MAGNIFY_HOST 覆盖）
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_example as M  # noqa: E402  复用 spec / widget_values / check

HOST = os.environ.get("MAGNIFY_HOST", "http://127.0.0.1:8189")
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PKG, "examples", "magnify_te_loop.json")

M.HOST = HOST

# 新式 object_info 把下拉框写成 ["COMBO", {...}]，原 spec() 会当成 socket，这里补一下
_orig_spec = M.spec


def _spec(info, ntype):
    s = _orig_spec(info, ntype)
    for it in s["inputs"]:
        if it["type"] == "COMBO":
            it["widget"] = True
    return s


M.spec = _spec

TYPES = ["LoadImage", "SaveImage", "Note",
         "MagnifyTile", "MagnifyMerge", "MagnifyTeLoop",
         "TESpeedSeedVR2Loader"]


def widget_or(m, t, name, given):
    return given[name]


def build(info):
    specs = {t: M.spec(info, t) for t in TYPES}
    nodes, links = [], []
    nid = [0]
    lid = [0]

    def add(ntype, pos, size, widgets=None, title=None, color=None, raw_widgets=None):
        nid[0] += 1
        s = specs[ntype]
        vals = raw_widgets if raw_widgets is not None else M.widget_values(s, widgets or {})
        node = {
            "id": nid[0], "type": ntype,
            "pos": list(pos), "size": list(size), "flags": {}, "order": 0, "mode": 0,
            "inputs": [dict({"name": it["name"],
                             "type": it["type"] if isinstance(it["type"], str) else "COMBO",
                             "link": None},
                            **({"widget": {"name": it["name"]}} if it["widget"] else {}))
                       for it in s["inputs"]],
            "outputs": [{"name": o["name"], "type": o["type"], "links": None}
                        for o in s["outputs"]],
            "properties": {"Node name for S&R": ntype},
            "widgets_values": vals,
        }
        if title:
            node["title"] = title
        if color:
            node["color"], node["bgcolor"] = color
        nodes.append(node)
        return node

    def link(src, out_slot, dst, in_name, ltype):
        lid[0] += 1
        tgt = [i for i, it in enumerate(dst["inputs"]) if it["name"] == in_name]
        if not tgt:
            raise SystemExit("%s 没有输入 %s" % (dst["type"], in_name))
        ti = tgt[0]
        links.append([lid[0], src["id"], out_slot, dst["id"], ti, ltype])
        dst["inputs"][ti]["link"] = lid[0]
        so = src["outputs"][out_slot]
        so["links"] = (so["links"] or []) + [lid[0]]

    note = add("Note", (80, 60), (470, 250))
    note["widgets_values"] = ["""Magnify × TE-Speed SeedVR2（逐块）示例

1. Magnify Tile 把图切成 N 块，输出分块 batch + plan + 超采尺寸。
2. Magnify TE Loop 在一个 prompt 内把这 N 块**逐张**喂给 TE 的 SeedVR2。
   —— TE 的集成节点没有 batch_size，多块一起喂会被当成视频帧，出现重影。
   —— max_long_edge=0 表示自动取 plan 的 resolution_long（TE 要的是长边）。
3. Magnify Merge 按 plan 把 N 张结果羽化拼回整图。

接 TE 时 max_tile_mp 可以放宽到 9~10（实测 9.38 MP 能跑，12 MP 才 OOM）。
3×2 六块约 110 s，4×1 四块约 105 s（3060 6 GB，1536×1024 @4×）。"""]
    note["properties"]["Node name for S&R"] = "Note"

    load = add("LoadImage", (80, 360), (420, 440), {"image": "example.png"})

    tile = add("MagnifyTile", (560, 330), (380, 400),
               {"tiling": True, "scale": 4.0, "grid_preset": "auto", "tolerance": 0.10,
                "overlap": 64, "supersample": 0.20, "multiple_of": 16,
                "max_tile_mp": 9.0, "max_tile_edge": 2560, "max_tiles": 9,
                "min_tile_src": 192, "model_mode": "size", "model_scale": 4,
                "resize_method": "bicubic", "preview": True},
               title="Magnify 分块 · Tile (自适应)", color=("#1b3a2f", "#2f6b52"))

    loader = add("TESpeedSeedVR2Loader", (560, 790), (400, 160), raw_widgets=[
        "seedvr2_3b_int8_convrot.safetensors", "ema_vae_fp16.safetensors"])

    loop = add("MagnifyTeLoop", (1000, 330), (360, 330),
               {"steps": 1, "mode": "speed", "seed": 42, "max_long_edge": 0,
                "color_correction_method": "lab", "attention_backend": "sage"},
               title="Magnify 超分 · TE Loop (逐块)", color=("#2a1b3a", "#4f2f6b"))

    merge = add("MagnifyMerge", (1420, 330), (330, 240),
                {"blend": "feather", "feather_power": 1.0, "color_match": "off",
                 "auto_crop": True},
                title="Magnify 合成 · Merge (羽化)", color=("#1b3a2f", "#2f6b52"))

    save = add("SaveImage", (1800, 330), (430, 520), {"filename_prefix": "magnify_te_loop"})

    link(load, 0, tile, "image", "IMAGE")
    link(tile, 0, loop, "image", "IMAGE")          # 分块 batch
    link(tile, 1, loop, "plan", "MAGNIFY_PLAN")    # 取 resolution_long
    link(loader, 0, loop, "model", "MODEL")
    link(loader, 1, loop, "vae", "VAE")
    link(loop, 0, merge, "image", "IMAGE")
    link(tile, 1, merge, "plan", "MAGNIFY_PLAN")
    link(merge, 0, save, "images", "IMAGE")

    for i, n in enumerate(nodes):
        n["order"] = i

    return {"last_node_id": nid[0], "last_link_id": lid[0], "nodes": nodes,
            "links": links, "groups": [], "config": {}, "extra": {}, "version": 0.4}


def main():
    info = M.fetch_info(TYPES)
    wf = build(info)
    bad = M.check(wf, info)
    print("节点 %d / 连线 %d" % (len(wf["nodes"]), len(wf["links"])))
    if bad:
        print("校验失败：")
        for b in bad:
            print("  - " + b)
        sys.exit(1)
    print("结构校验通过")
    if "--check" not in sys.argv:
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(wf, f, ensure_ascii=False, indent=1)
        print("写出 " + OUT)


if __name__ == "__main__":
    main()
