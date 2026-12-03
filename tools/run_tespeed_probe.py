"""TE-Speed 的 SeedVR2 集成节点 与 Magnify 分块的兼容性实测。

用法：
    python tools/run_tespeed_probe.py one               # 不分块（batch=1）对照
    python tools/run_tespeed_probe.py tile [vb] [tov]   # 全链路 6 块
    python tools/run_tespeed_probe.py raw [mode] [steps]# 只存超分吐回的 6 张块
    python tools/run_tespeed_probe.py repeat            # 同一张图 ×6 当 batch
    python tools/run_tespeed_probe.py size 1024         # 只测输出尺寸（max_long_edge 语义）
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

BASE = os.environ.get("MAGNIFY_HOST", "http://127.0.0.1:8188")
IMG = "magnify_probe_src.png"
# 用环境变量切换权重，方便对比 int8 / fp8 两条路
DIT = os.environ.get("TESPEED_DIT", "seedvr2_3b_int8_convrot.safetensors")
VAE = "ema_vae_fp16.safetensors"


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise SystemExit("POST %s %s\n%s" % (path, e.code, e.read().decode("utf-8", "replace")[:2500]))


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read())


CACHE = {}


def spec_of(cls):
    if cls not in CACHE:
        d = get("/object_info/" + cls)[cls]
        CACHE[cls] = (d["input"].get("required", {}), d["input"].get("optional", {}),
                      d.get("input_order", {}))
    return CACHE[cls]


def build(cls, values):
    req, opt, order = spec_of(cls)
    inputs = {}
    for name in order.get("required", list(req)) + order.get("optional", list(opt)):
        if name in values:
            inputs[name] = values[name]
            continue
        spec = req.get(name) or opt.get(name)
        t = spec[0]
        o = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if isinstance(t, list):
            inputs[name] = t[0]
        elif t in ("COMBO", "SELECT"):
            ch = o.get("options") or []
            inputs[name] = o.get("default", ch[0] if ch else None)
        elif t == "INT":
            inputs[name] = o.get("default", 0)
        elif t == "FLOAT":
            inputs[name] = o.get("default", 0.0)
        elif t == "STRING":
            inputs[name] = o.get("default", "")
        elif t == "BOOLEAN":
            inputs[name] = o.get("default", False)
        else:
            inputs[name] = o.get("default")
    return {"class_type": cls, "inputs": inputs}


def run(prompt, label, timeout=900):
    t0 = time.time()
    pid = post("/prompt", {"prompt": prompt, "client_id": "tespeed-probe"})["prompt_id"]
    print("[%s] prompt %s" % (label, pid))
    while time.time() - t0 < timeout:
        time.sleep(2)
        h = get("/history/" + pid)
        if pid in h:
            e = h[pid]
            st = e.get("status", {})
            print("[%s] %.1fs status=%s" % (label, time.time() - t0, st.get("status_str")))
            if st.get("status_str") != "success":
                for m in st.get("messages", []):
                    if m[0] == "execution_error":
                        print("   ERROR:", str(m[1].get("exception_message"))[:600])
            for nid, out in e.get("outputs", {}).items():
                for k, v in out.items():
                    print("   out", nid, k, "->", str(v)[:220])
            return e
    print("[%s] 超时" % label)
    return None


def tile_node(mp=2.0, edge=1600):
    return build("MagnifyTile", {
        "image": ["1", 0], "tiling": True, "scale": 2.0, "grid_preset": "auto", "tolerance": 0.10,
        "overlap": 64, "supersample": 0.20, "multiple_of": 16, "max_tile_mp": mp,
        "max_tile_edge": edge, "max_tiles": 9, "min_tile_src": 192,
        "model_mode": "size", "model_scale": 4, "resize_method": "bicubic",
        "preview": False,
    })


def loader_node():
    return build("TESpeedSeedVR2Loader", {"dit_name": DIT, "vae_name": VAE})


def up_node(images, max_long_edge, vb=1, tov=0, mode="speed", steps=1):
    return build("TESpeedSeedVR2Integrated", {
        "model": ["3", 0], "vae": ["3", 1], "images": images,
        "max_long_edge": max_long_edge, "steps": steps, "mode": mode,
        "attention_backend": "sage", "vae_tiling": "auto",
        "temporal_overlap": tov, "video_batch_size": vb,
    })


def size_test(long_edge):
    print("\n=== max_long_edge=%d" % long_edge)
    run({"1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
         "3": loader_node(),
         "4": up_node(["1", 0], long_edge),
         "5": build("SaveImage", {"images": ["4", 0], "filename_prefix": "tespeed_size"})},
        "size%d" % long_edge)


def one_test():
    print("\n=== 不分块（batch=1）走 TE-Speed 作对照")
    run({"1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
         "2": tile_node(mp=64.0, edge=16384),
         "3": loader_node(),
         "4": up_node(["2", 0], ["2", 3]),
         "5": build("SaveImage", {"images": ["4", 0], "filename_prefix": "tespeed_one"})},
        "one")


def raw_test(mode="speed", steps=1, prefix="tespeed_raw"):
    print("\n=== 只存 TE-Speed 吐回来的块（6 张, mode=%s steps=%d）" % (mode, steps))
    run({"1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
         "2": tile_node(),
         "3": loader_node(),
         "4": up_node(["2", 0], ["2", 3], mode=mode, steps=steps),
         "5": build("SaveImage", {"images": ["4", 0], "filename_prefix": prefix})},
        "raw." + prefix)


def tile_test(vb=1, tov=0, prefix="tespeed_tiles"):
    print("\n=== 全链路：6 块走 TE-Speed (video_batch_size=%d, temporal_overlap=%d)" % (vb, tov))
    run({"1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
         "2": tile_node(),
         "3": loader_node(),
         "4": up_node(["2", 0], ["2", 3], vb=vb, tov=tov),
         "5": build("MagnifyMerge", {"image": ["4", 0], "plan": ["2", 1],
                                     "blend": "feather", "feather_power": 1.0,
                                     "color_match": "off", "auto_crop": True}),
         "6": build("SaveImage", {"images": ["5", 0], "filename_prefix": prefix})},
        "tiles." + prefix)


def repeat_test():
    print("\n=== 同一张图 x6 当 batch 喂 TE-Speed（串味则说明按视频处理）")
    run({"1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
         "2": build("RepeatImageBatch", {"image": ["1", 0], "amount": 6}),
         "3": loader_node(),
         "4": up_node(["2", 0], 768),
         "5": build("SaveImage", {"images": ["4", 0], "filename_prefix": "tespeed_repeat"})},
        "repeat")


def single_tile_test(name="magnify_tile2.png", prefix="tespeed_single"):
    """单张块（batch=1）走 TE-Speed，和 batch 版对照，判断串味是不是 batch 造成的。"""
    print("\n=== 单张 %s（batch=1）走 TE-Speed，max_long_edge=548" % name)
    run({"1": {"class_type": "LoadImage", "inputs": {"image": name}},
         "3": loader_node(),
         "4": up_node(["1", 0], 548),
         "5": build("SaveImage", {"images": ["4", 0], "filename_prefix": prefix})},
        "single")


def passthrough_test(prefix="tespeed_pass"):
    """tiling=false：整图一张 -> TE-Speed int8 -> Merge 直通。验证"关掉分块就能用 int8"。"""
    print("\n=== tiling=false 直通：整图 -> TE-Speed(%s) -> Merge 直通" % DIT)
    run({"1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
         "2": build("MagnifyTile", {
             "image": ["1", 0], "tiling": False, "scale": 2.0, "grid_preset": "auto",
             "tolerance": 0.10, "overlap": 64, "supersample": 0.20, "multiple_of": 16,
             "max_tile_mp": 4.0, "max_tile_edge": 2560, "max_tiles": 9,
             "min_tile_src": 192, "model_mode": "size", "model_scale": 4,
             "resize_method": "bicubic", "preview": False}),
         "3": loader_node(),
         "4": up_node(["2", 0], ["2", 3]),      # resolution_long -> max_long_edge
         "5": build("MagnifyMerge", {"image": ["4", 0], "plan": ["2", 1],
                                     "blend": "feather", "feather_power": 1.0,
                                     "color_match": "off", "auto_crop": True}),
         "6": build("SaveImage", {"images": ["5", 0], "filename_prefix": prefix})},
        "pass." + prefix)


if __name__ == "__main__":
    m = sys.argv[1] if len(sys.argv) > 1 else "one"
    if m == "size":
        size_test(int(sys.argv[2]) if len(sys.argv) > 2 else 1024)
    elif m == "single":
        single_tile_test(sys.argv[2] if len(sys.argv) > 2 else "magnify_tile2.png",
                         sys.argv[3] if len(sys.argv) > 3 else "tespeed_single")
    elif m == "one":
        one_test()
    elif m == "pass":
        passthrough_test(sys.argv[2] if len(sys.argv) > 2 else "tespeed_pass")
    elif m == "repeat":
        repeat_test()
    elif m == "raw":
        raw_test(sys.argv[2] if len(sys.argv) > 2 else "speed",
                 int(sys.argv[3]) if len(sys.argv) > 3 else 1,
                 sys.argv[4] if len(sys.argv) > 4 else "tespeed_raw")
    else:
        tile_test(int(sys.argv[2]) if len(sys.argv) > 2 else 1,
                  int(sys.argv[3]) if len(sys.argv) > 3 else 0,
                  sys.argv[4] if len(sys.argv) > 4 else "tespeed_tiles")
