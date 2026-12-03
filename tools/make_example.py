# -*- coding: utf-8 -*-
"""生成一个可直接双击打开的 UI 格式工作流：LoadImage -> MagnifyTile -> SeedVR2 -> MagnifyMerge -> SaveImage。

槽位顺序全部从运行中的 ComfyUI /object_info 读，避免手写 slot 索引出错。
用法：python tools\\make_example.py            （写到 examples\\magnify_seedvr2.json）
      python tools\\make_example.py --check    （只做结构校验）
"""
import json
import os
import sys
import urllib.request

HOST = "http://127.0.0.1:8188"
PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(PKG, "examples", "magnify_seedvr2.json")

# SeedVR2 三个节点的 widgets_values 直接从用户现有工作流抄，保证顺序绝对正确
SEED_DIT = ["seedvr2_ema_3b_fp8_e4m3fn.safetensors", "cuda:0", 32, False, "cpu", False,
            "flash_attn_2"]
SEED_VAE = ["ema_vae_fp16.safetensors", "cuda:0", True, 512, 128, True, 512, 128,
            "false", "none", False]
SEED_UP = [3125633292, "randomize", 1024, 0, 1, False, "lab", 0, 0, 0, 0, "cpu", False]


def local_info():
    """Magnify 节点可能还没装进 custom_nodes，直接用本包的 INPUT_TYPES 造 spec。"""
    import importlib.util
    spec_ = importlib.util.spec_from_file_location(
        "ComfyUI_magnify", os.path.join(PKG, "__init__.py"))
    mod = importlib.util.module_from_spec(spec_)
    sys.modules["ComfyUI_magnify"] = mod
    spec_.loader.exec_module(mod)
    nodes_mod = mod
    out = {}
    for name, cls in nodes_mod.NODE_CLASS_MAPPINGS.items():
        it = cls.INPUT_TYPES()
        req = it.get("required", {})
        opt = it.get("optional", {})
        ins = {}
        order = {"required": list(req), "optional": list(opt)}
        for name2, s in list(req.items()) + list(opt.items()):
            ins[name2] = list(s)
        out[name] = {"input": {"required": req, "optional": opt}, "input_order": order,
                     "output": list(cls.RETURN_TYPES),
                     "output_name": list(cls.RETURN_NAMES),
                     "output_node": getattr(cls, "OUTPUT_NODE", False)}
    out["Note"] = {"input": {"required": {}, "optional": {}},
                   "input_order": {"required": [], "optional": []},
                   "output": [], "output_name": []}
    return out


def fetch_info(types):
    with urllib.request.urlopen(HOST + "/object_info", timeout=60) as r:
        info = json.load(r)
    info = {t: info[t] for t in types if t in info}
    info.update(local_info())
    missing = [t for t in types if t not in info]
    if missing:
        raise SystemExit("不认识的节点类型：%s" % missing)
    return info


def spec(info, ntype):
    d = info[ntype]
    req = d.get("input", {}).get("required", {})
    opt = d.get("input", {}).get("optional", {})
    order = d.get("input_order", {})
    names = list(order.get("required", list(req))) + list(order.get("optional", list(opt)))
    ins = []
    for name in names:
        s = req.get(name) or opt.get(name)
        t = s[0]
        meta = s[1] if len(s) > 1 else {}
        is_widget = (isinstance(t, list) or t in ("INT", "FLOAT", "STRING", "BOOLEAN"))
        if meta.get("forceInput"):
            is_widget = False
        ins.append({"name": name, "type": t, "meta": meta, "widget": is_widget})
    outs = []
    for t, name in zip(d.get("output", []), d.get("output_name", [])):
        outs.append({"name": name, "type": t})
    return {"inputs": ins, "outputs": outs}


def widget_values(cls_spec, given):
    """按输入顺序取 widget 值：given 里的名字覆盖，其余用默认值。

    注意 seed 类输入：ComfyUI 前端会**自动**给它加一个"生成后控制"小部件
    （值域 fixed / increment / decrement / randomize），序列化时要多写一格，
    否则后面的值会整体错位一格（表现为 "lab is not in [...]" 这类报错）。
    """
    vals = []
    for it in cls_spec["inputs"]:
        if not it["widget"]:
            continue
        m = it["meta"]
        t = it["type"]
        if it["name"] in given:
            vals.append(given[it["name"]])
        elif isinstance(t, list):
            vals.append(m.get("default", t[0]))
        elif t == "INT":
            vals.append(m.get("default", 0))
        elif t == "FLOAT":
            vals.append(m.get("default", 0.0))
        elif t == "BOOLEAN":
            vals.append(m.get("default", False))
        else:
            vals.append(m.get("default", ""))
        if m.get("control_after_generate") or it["name"] in ("seed", "noise_seed"):
            vals.append("randomize")
    return vals


def build():
    types = ["LoadImage", "MagnifyTile", "MagnifyMerge", "SaveImage",
             "SeedVR2LoadDiTModel", "SeedVR2LoadVAEModel", "SeedVR2VideoUpscaler",
             "Note"]
    info = fetch_info(types)
    specs = {t: spec(info, t) for t in types}

    nodes, links = [], []
    nid = [0]
    lid = [0]

    def add(ntype, pos, size, widgets=None, title=None, color=None):
        nid[0] += 1
        s = specs[ntype]
        vals = widget_values(s, widgets or {})
        if ntype in ("SeedVR2LoadDiTModel", "SeedVR2LoadVAEModel", "SeedVR2VideoUpscaler"):
            vals = {"SeedVR2LoadDiTModel": SEED_DIT, "SeedVR2LoadVAEModel": SEED_VAE,
                    "SeedVR2VideoUpscaler": SEED_UP}[ntype]
        node = {
            "id": nid[0], "type": ntype,
            "pos": list(pos), "size": list(size), "flags": {}, "order": 0, "mode": 0,
            "inputs": [dict({"name": it["name"], "type": it["type"] if isinstance(it["type"], str) else "COMBO",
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
            node["color"] = color[0]
            node["bgcolor"] = color[1]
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
        if dst["inputs"][ti].get("widget") and dst["inputs"][ti]["widget"]:
            pass
        so = src["outputs"][out_slot]
        so["links"] = (so["links"] or []) + [lid[0]]

    note = add("Note", (120, 60), (420, 210))
    note["widgets_values"] = ["""Magnify 示例：自适应分块 + 超采分辨率 + 羽化合成

1. Magnify Tile 自动选分块形态（auto），并按 max_tile_mp 预算加密块数。
2. Tile.image = 分块 batch；Tile.resolution = 短边目标，接 SeedVR2 的 resolution；
   Tile.resolution_long = 长边目标，给只吃长边的工作流用。
3. SeedVR2 的 batch_size 必须为 1、temporal_overlap 为 0，
   否则它会把分块当成视频帧做时序注意力。
4. Magnify Merge 只需要 image + plan，块尺寸随意（会自动对齐）。

6 GB 显存建议：max_tile_mp=2.0、max_tile_edge=1600。
先跑 scale=2.0 验证链路，再改 4.0 出片。"""]
    note["properties"]["Node name for S&R"] = "Note"

    load = add("LoadImage", (120, 320), (420, 460), {"image": "example.png"})
    tile = add("MagnifyTile", (620, 300), (360, 380),
               {"tiling": True, "scale": 2.0, "grid_preset": "auto", "tolerance": 0.10, "overlap": 64,
                "supersample": 0.20, "multiple_of": 16, "max_tile_mp": 2.0,
                "max_tile_edge": 1600, "max_tiles": 9, "min_tile_src": 192,
                "model_mode": "size",
                "model_scale": 4, "resize_method": "bicubic", "preview": True},
               color=("#1b3a2f", "#2f6b52"))
    dit = add("SeedVR2LoadDiTModel", (620, 740), (380, 320))
    vae = add("SeedVR2LoadVAEModel", (620, 1100), (380, 330))
    up = add("SeedVR2VideoUpscaler", (1060, 300), (360, 400),
             color=("#3a2a1b", "#6b4f2f"))
    merge = add("MagnifyMerge", (1480, 300), (320, 230),
                {"blend": "feather", "feather_power": 1.0, "color_match": "off",
                 "auto_crop": True}, color=("#1b3a2f", "#2f6b52"))
    save = add("SaveImage", (1840, 300), (420, 520), {"filename_prefix": "magnify"})

    link(load, 0, tile, "image", "IMAGE")
    link(tile, 0, up, "image", "IMAGE")            # Tile.image（分块 batch）
    link(tile, 1, merge, "plan", "MAGNIFY_PLAN")   # plan
    link(tile, 2, up, "resolution", "INT")         # resolution（短边）
    link(dit, 0, up, "dit", "SEEDVR2_DIT")
    link(vae, 0, up, "vae", "SEEDVR2_VAE")
    link(up, 0, merge, "image", "IMAGE")
    link(merge, 0, save, "images", "IMAGE")

    for i, n in enumerate(nodes):
        n["order"] = i

    return {"last_node_id": nid[0], "last_link_id": lid[0], "nodes": nodes,
            "links": links, "groups": [], "config": {}, "extra": {}, "version": 0.4}


def check(wf, info):
    """结构校验：连线类型、必填输入、端点存在性。"""
    bad = []
    by_id = {n["id"]: n for n in wf["nodes"]}
    for L in wf["links"]:
        lid, a, aslot, b, bslot, ltype = L
        if a not in by_id or b not in by_id:
            bad.append("link %d 端点不存在" % lid)
            continue
        sa = spec(info, by_id[a]["type"])
        sb = spec(info, by_id[b]["type"])
        at = sa["outputs"][aslot]["type"]
        it = sb["inputs"][bslot]
        bt = it["type"] if isinstance(it["type"], str) else "COMBO"
        if at != ltype or (bt != ltype and not (ltype == "INT" and bt in ("INT", "FLOAT"))):
            bad.append("link %d 类型不符 %s(%s) -> %s(%s)" % (lid, at, by_id[a]["type"], bt, it["name"]))
        if it["widget"] and it["name"] not in ("resolution",):
            print("     提示：%s.%s 是 widget 输入被连线占用（ComfyUI 允许，但值会被覆盖）"
                  % (by_id[b]["type"], it["name"]))
    for n in wf["nodes"]:
        s = spec(info, n["type"])
        if n["type"] == "Note":
            continue
        for it in s["inputs"]:
            meta = it["meta"]
            required = it["name"] in (info[n["type"]]["input_order"].get("required") or [])
            linked = n["inputs"][s["inputs"].index(it)]["link"] is not None
            if required and not linked and not it["widget"] and not meta.get("default"):
                bad.append("%s 的必填输入 %s 未连接" % (n["type"], it["name"]))
        nw = sum(1 for it in s["inputs"] if it["widget"])
        nw += sum(1 for it in s["inputs"]
                  if it["widget"] and (it["meta"].get("control_after_generate")
                                       or it["name"] in ("seed", "noise_seed")))
        if n["type"] not in ("SeedVR2LoadDiTModel", "SeedVR2LoadVAEModel",
                             "SeedVR2VideoUpscaler") and nw != len(n["widgets_values"]):
            bad.append("%s widgets_values 个数 %d != widget 输入 %d"
                       % (n["type"], len(n["widgets_values"]), nw))
    return bad


if __name__ == "__main__":
    info_types = ["LoadImage", "MagnifyTile", "MagnifyMerge", "SaveImage",
                  "SeedVR2LoadDiTModel", "SeedVR2LoadVAEModel", "SeedVR2VideoUpscaler",
                  "Note"]
    info = fetch_info(info_types)
    wf = build()
    bad = check(wf, info)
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
