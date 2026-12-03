"""真实 SeedVR2 + Magnify 两节点端到端验证。

前提：ComfyUI 已在 127.0.0.1:8188 运行（且该进程有 D 盘写权限）。
用法：python tools/run_seedvr2_probe.py [dit模型文件名] [scale]
"""
import json, os, sys, time, urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:8188"
PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
import importlib.util

spec = importlib.util.spec_from_file_location("ComfyUI_magnify", PKG / "__init__.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["ComfyUI_magnify"] = mod
spec.loader.exec_module(mod)

DIT = sys.argv[1] if len(sys.argv) > 1 else "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")
        raise SystemExit("POST %s 失败 %s\n%s" % (path, e.code, body[:3000]))


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=60) as r:
        return json.loads(r.read())


def spec_of(node_class):
    """(name, [required names in order], [optional names in order]) from the live server."""
    info = get("/object_info/" + node_class)[node_class]
    req = info["input"].get("required", {})
    opt = info["input"].get("optional", {})
    order = info.get("input_order", {})
    rq = order.get("required", list(req))
    op = order.get("optional", list(opt))
    return req, opt, rq, op


def build(node_class, values):
    req, opt, rq, op = spec_of(node_class)
    inputs = {}
    for name in rq + op:
        if name in values:
            inputs[name] = values[name]
            continue
        spec = req.get(name) or opt.get(name)
        t = spec[0]
        opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if isinstance(t, list):
            inputs[name] = t[0]
        elif t in ("COMBO", "SELECT"):
            choices = opts.get("options") or []
            inputs[name] = opts.get("default", choices[0] if choices else None)
        elif t == "INT":
            inputs[name] = opts.get("default", 0)
        elif t == "FLOAT":
            inputs[name] = opts.get("default", 0.0)
        elif t == "STRING":
            inputs[name] = opts.get("default", "")
        elif t == "BOOLEAN":
            inputs[name] = opts.get("default", False)
        else:
            inputs[name] = opts.get("default")
    return {"class_type": node_class, "inputs": inputs}


def main():
    # 1. 输入图（需事先放进 ComfyUI/input；本脚本不写 D 盘）
    from PIL import Image
    inp_dir = Path(r"D:\ComfyUI-aki-v3\ComfyUI\input")
    src = inp_dir / (sys.argv[3] if len(sys.argv) > 3 else "magnify_probe_src.png")
    if not src.exists():
        raise SystemExit("找不到输入图：%s（请先放进 ComfyUI/input）" % src)
    print("[probe] 输入图", src.name, Image.open(src).size)

    tile_spec = mod.NODE_CLASS_MAPPINGS["MagnifyTile"].INPUT_TYPES()
    tile_names = tile_spec["required"] if isinstance(tile_spec, dict) else tile_spec[0]["required"]
    print("[probe] MagnifyTile required:", list(tile_names))
    print("[probe] DiT 模型:", DIT, " scale:", SCALE)

    prompt = {}
    prompt["1"] = {"class_type": "LoadImage", "inputs": {"image": src.name}}
    prompt["2"] = build("MagnifyTile", {
        "image": ["1", 0], "tiling": True, "scale": SCALE, "grid_preset": "auto", "tolerance": 0.10,
        "overlap": 64, "supersample": 0.20, "multiple_of": 16, "max_tile_mp": 2.0,
        "max_tile_edge": 1600, "max_tiles": 9, "min_tile_src": 192,
        "model_mode": "size", "model_scale": 4, "resize_method": "bicubic",
    })
    prompt["3"] = build("SeedVR2LoadDiTModel", {"model": DIT, "device": "cuda:0",
                                               "blocks_to_swap": 0, "offload_device": "cpu",
                                               "cache_model": False, "attention_mode": "sdpa"})
    prompt["4"] = build("SeedVR2LoadVAEModel", {"model": "ema_vae_fp16.safetensors", "device": "cuda:0"})
    prompt["5"] = build("SeedVR2VideoUpscaler", {
        "image": ["2", 0], "dit": ["3", 0], "vae": ["4", 0],
        "resolution": ["2", 2], "max_resolution": 0, "batch_size": 1,
        "uniform_batch_size": False, "color_correction": "lab",
        "temporal_overlap": 0, "prepend_frames": 0, "offload_device": "cpu",
    })
    prompt["6"] = build("MagnifyMerge", {"image": ["5", 0], "plan": ["2", 1],
                                         "blend": "feather", "feather_power": 1.0,
                                         "color_match": "off", "auto_crop": True})
    prompt["7"] = build("SaveImage", {"images": ["6", 0], "filename_prefix": "magnify_probe"})

    print("[probe] 提交", len(prompt), "个节点")
    t0 = time.time()
    res = post("/prompt", {"prompt": prompt, "client_id": "magnify-probe"})
    pid = res["prompt_id"]
    print("[probe] prompt_id", pid)

    last = 0
    while time.time() - t0 < 900:
        time.sleep(2)
        h = get("/history/" + pid)
        if pid in h:
            entry = h[pid]
            st = entry.get("status", {})
            print("[probe] 完成 in %.1fs  status=%s" % (time.time() - t0, st.get("status_str")))
            if st.get("status_str") != "success":
                for m in st.get("messages", []):
                    print("   ", str(m)[:400])
            for nid, out in entry.get("outputs", {}).items():
                for k, v in out.items():
                    print("[probe] output", nid, k, "->", str(v)[:200])
            return 0
        q = get("/queue")
        n = len(q.get("queue_running", [])) + len(q.get("queue_pending", []))
        if n != last:
            print("[probe] 队列", n, "  %.0fs" % (time.time() - t0))
            last = n
    print("[probe] 超时")
    return 1


if __name__ == "__main__":
    sys.exit(main())
