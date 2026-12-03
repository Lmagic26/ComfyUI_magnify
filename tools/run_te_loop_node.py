# -*- coding: utf-8 -*-
"""验证 Magnify TE Loop 节点：一次 prompt 内逐块调用 TE，量总耗时并出图。

链路：LoadImage -> MagnifyTile(lab) -> Magnify TE Loop -> MagnifyMerge(lab) -> SaveImage

用法：python tools/run_te_loop_node.py [图片名] [倍率]
"""
import json
import os
import sys
import time
import urllib.error
import urllib.request

HOST = os.environ.get("MAGNIFY_HOST", "http://127.0.0.1:8189")
COMFY = os.environ.get("COMFY_ROOT", r"D:\ComfyUI-aki-v3\ComfyUI")
OUTPUT_DIR = os.path.join(COMFY, "output")

IMG = sys.argv[1] if len(sys.argv) > 1 else "magnify_probe_1536.png"
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0
MAX_TILES = int(os.environ.get("MAGNIFY_MAX_TILES", "9"))
SUPER = float(os.environ.get("MAGNIFY_SUPER", "0.20"))
PRESET = os.environ.get("MAGNIFY_PRESET", "auto")
DIT = os.environ.get("TESPEED_DIT", "seedvr2_3b_int8_convrot.safetensors")
TAG = "te_loopnode_%d" % int(time.time() % 100000)


def post(prompt):
    body = json.dumps({"prompt": prompt, "client_id": "magnify-te-loopnode"}).encode()
    req = urllib.request.Request(
        HOST + "/prompt", data=body, headers={"Content-Type": "application/json"}
    )
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def wait(pid, timeout=3600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            hist = json.loads(
                urllib.request.urlopen("%s/history/%s" % (HOST, pid), timeout=60).read()
            )
        except urllib.error.HTTPError as e:
            raise SystemExit("[%s] /history HTTP %s" % (pid, e.code))
        if pid in hist:
            entry = hist[pid]
            st = entry.get("status", {})
            if st.get("completed") or st.get("status_str") == "error":
                if st.get("status_str") == "error":
                    for m in st.get("messages", []):
                        print("   !!", m)
                return entry, time.time() - t0
        time.sleep(1.0)
    raise SystemExit("[%s] 超时" % pid)


def main():
    prompt = {
        "1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
        "2": {
            "class_type": "MagnifyTileLab",
            "inputs": {
                "image": ["1", 0],
                "tiling": True,
                "scale": SCALE,
                "grid_preset": PRESET,
                "tolerance": 0.10,
                "overlap": 64,
                "supersample": SUPER,
                "multiple_of": 16,
                "max_tile_mp": 9.0,
                "max_tile_edge": 2560,
                "max_tiles": MAX_TILES,
                "min_tile_src": 192,
                "model_mode": "size",
                "model_scale": 4,
                "resize_method": "bicubic",
                "preview": False,
            },
        },
        "3": {
            "class_type": "TESpeedSeedVR2Loader",
            "inputs": {"dit_name": DIT, "vae_name": "ema_vae_fp16.safetensors"},
        },
        "4": {
            "class_type": "MagnifyTeLoop",
            "inputs": {
                "image": ["2", 0],
                "model": ["3", 0],
                "vae": ["3", 1],
                "plan": ["2", 1],
                "steps": 1,
                "mode": "speed",
                "seed": 42,
                "max_long_edge": 0,
                "color_correction_method": "lab",
                "attention_backend": "sage",
            },
        },
        "5": {
            "class_type": "MagnifyMergeLab",
            "inputs": {"image": ["4", 0], "plan": ["2", 1], "blend": "feather"},
        },
        "6": {
            "class_type": "SaveImage",
            "inputs": {"images": ["5", 0], "filename_prefix": TAG},
        },
    }

    r = post(prompt)
    pid = r["prompt_id"]
    entry, dt = wait(pid)
    st = entry.get("status", {})
    print("总耗时 %.1f s  status=%s" % (dt, st.get("status_str")))
    for nid, label in (("2", "Tile"), ("4", "TE Loop"), ("5", "Merge")):
        o = entry.get("outputs", {}).get(nid)
        if isinstance(o, dict) and o.get("text"):
            print("  [%s] %s" % (label, o["text"][-1].replace("\n", "\n       ")))
    files = entry.get("outputs", {}).get("6", {}).get("images", [])
    for f in files:
        print("  输出 " + os.path.join(OUTPUT_DIR, f["filename"]))


if __name__ == "__main__":
    main()
