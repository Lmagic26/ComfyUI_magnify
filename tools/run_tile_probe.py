# -*- coding: utf-8 -*-
"""通过 /prompt 直接跑 MagnifyTile + PreviewImage，抓真实报错。

    python tools\\run_tile_probe.py [图片文件名] [scale]
"""
import json
import sys
import time
import urllib.request
import uuid

HOST = "http://127.0.0.1:8188"


def get(p):
    with urllib.request.urlopen(HOST + p, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def post(p, body):
    req = urllib.request.Request(HOST + p, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode("utf-8"))


def main():
    img = sys.argv[1] if len(sys.argv) > 1 else "example.png"
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
    oi = get("/object_info/MagnifyTile")["MagnifyTile"]
    print("required:", list(oi["input"]["required"].keys()))

    graph = {
        "1": {"class_type": "LoadImage", "inputs": {"image": img}},
        "2": {"class_type": "MagnifyTile", "inputs": {
            "image": ["1", 0],
            "scale": scale, "grid_preset": "auto", "tolerance": 0.10,
            "overlap": 64, "supersample": 0.20, "multiple_of": 16,
            "max_tile_mp": 4.0, "max_tile_edge": 2560, "max_tiles": 9,
            "min_tile_src": 192, "model_mode": "size", "model_scale": 4,
            "resize_method": "bicubic"}},
        "3": {"class_type": "PreviewImage", "inputs": {"images": ["2", 12]}},
    }
    cid = uuid.uuid4().hex
    res = post("/prompt", {"prompt": graph, "client_id": cid})
    print("queued:", res)
    pid = res.get("prompt_id")
    for _ in range(120):
        time.sleep(1)
        h = get("/history/" + pid)
        if pid in h:
            e = h[pid]
            st = e.get("status", {})
            print("status:", st.get("status_str"), "completed:", st.get("completed"))
            for m in st.get("messages", []):
                if m[0] in ("execution_error", "execution_interrupted"):
                    print("!! ", m[0])
                    print(json.dumps(m[1], ensure_ascii=False, indent=2)[:4000])
            for k, v in (e.get("outputs") or {}).items():
                print("output", k, list(v.keys()))
            return 0
    print("timeout")
    return 1


if __name__ == "__main__":
    sys.exit(main())
