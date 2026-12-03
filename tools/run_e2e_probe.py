# -*- coding: utf-8 -*-
"""端到端实跑：LoadImage → MagnifyTile → ImageResize+（假超分）→ MagnifyMerge → SaveImage。

    python tools\\run_e2e_probe.py [图片名] [scale]

重点是确认 /history 能正常序列化（之前把张量塞进 ui 会让它 500，前端随即断连）。
"""
import json
import os
import sys
import time
import urllib.request
import uuid

HOST = os.environ.get("MAGNIFY_HOST", "http://127.0.0.1:8188")


def get(path):
    with urllib.request.urlopen(HOST + path, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def post(path, body):
    req = urllib.request.Request(HOST + path, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    img = sys.argv[1] if len(sys.argv) > 1 else "magnify_probe_src.png"
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    preview = (sys.argv[3].lower() not in ("0", "false", "off")) if len(sys.argv) > 3 else True
    tiling = (sys.argv[4].lower() not in ("0", "false", "off")) if len(sys.argv) > 4 else True

    # 假超分：tiling 时按 plan 的长/短边拉伸到 R；直通时就是普通 2× 放大
    if tiling:
        fake = {"class_type": "ImageResize+", "inputs": {
            "image": ["2", 0], "width": ["2", 3], "height": ["2", 2],
            "interpolation": "lanczos", "method": "stretch",
            "condition": "always", "multiple_of": 8}}
    else:
        fake = {"class_type": "ImageScaleBy", "inputs": {
            "image": ["2", 0], "upscale_method": "lanczos", "scale_by": scale}}

    graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": img}},
        "2": {"class_type": "MagnifyTile", "inputs": {
            "image": ["1", 0], "tiling": tiling, "scale": scale,
            "grid_preset": "auto", "tolerance": 0.10,
            "overlap": 64, "supersample": 0.20, "multiple_of": 16,
            "max_tile_mp": 4.0, "max_tile_edge": 2560, "max_tiles": 9,
            "min_tile_src": 192, "model_mode": "size", "model_scale": 4,
            "resize_method": "bicubic", "preview": preview}},
        "3": fake,
        "4": {"class_type": "MagnifyMerge", "inputs": {
            "image": ["3", 0], "plan": ["2", 1], "blend": "feather",
            "feather_power": 1.0, "color_match": "off", "auto_crop": True}},
        "5": {"class_type": "SaveImage", "inputs": {
            "images": ["4", 0], "filename_prefix": "magnify_e2e"}},
    }

    pid = post("/prompt", {"prompt": graph, "client_id": uuid.uuid4().hex}).get("prompt_id")
    print("prompt_id:", pid)

    for _ in range(300):
        time.sleep(1)
        try:
            h = get("/history/" + pid)          # 这一步以前会 500
        except Exception as e:                   # noqa: BLE001
            print("!! /history 失败（就是之前那个崩溃）:", e)
            return 1
        if pid not in h:
            continue
        e = h[pid]
        st = e.get("status", {})
        print("status:", st.get("status_str"), "completed:", st.get("completed"))
        for m in st.get("messages", []):
            if m[0] in ("execution_error", "execution_interrupted"):
                print("!!", m[0])
                print(json.dumps(m[1], ensure_ascii=False, indent=2)[:3000])
                return 1
        outs = e.get("outputs") or {}
        for k, v in outs.items():
            if "images" in v:
                for im in v["images"]:
                    print("output", k, "->", im.get("filename"), im.get("type"))
            if "text" in v:
                print("output", k, "text:", json.dumps(v["text"], ensure_ascii=False)[:200])
        return 0
    print("timeout")
    return 1


if __name__ == "__main__":
    sys.exit(main())
