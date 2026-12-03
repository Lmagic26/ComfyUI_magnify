# -*- coding: utf-8 -*-
"""从运行中的 ComfyUI 历史里统计"渲染像素 -> 耗时"，用来给显存/时间预算定标。

只读 /history 与磁盘上的输入图尺寸，不占用 GPU。
"""
import json
import os
import sys
import urllib.request

from PIL import Image

HOST = "http://127.0.0.1:8188"
INPUT_DIR = r"D:\ComfyUI-aki-v3\ComfyUI\input"


def get(path):
    with urllib.request.urlopen(HOST + path, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def node_of(graph, cls):
    return [(k, v) for k, v in graph.items() if v.get("class_type") == cls]


def img_size(name):
    p = os.path.join(INPUT_DIR, name)
    if not os.path.isfile(p):
        return None
    with Image.open(p) as im:
        return im.size


def ts(msgs, kind):
    for m in msgs:
        if m[0] == kind:
            return m[1].get("timestamp")
    return None


def main():
    hist = get("/history?max_items=100")
    rows = []
    for pid, h in hist.items():
        st = h.get("status", {})
        msgs = st.get("messages", [])
        t0, t1 = ts(msgs, "execution_start"), ts(msgs, "execution_success")
        if not (t0 and t1):
            continue
        secs = (t1 - t0) / 1000.0
        graph = h.get("prompt", [None, None, {}])[2] if isinstance(
            h.get("prompt"), list) else {}
        ups = node_of(graph, "SeedVR2VideoUpscaler")
        if not ups:
            continue
        for nid, node in ups:
            inp = node.get("inputs", {})
            R = inp.get("resolution")
            if not isinstance(R, int):
                continue
            src = None
            for lid, ln in node_of(graph, "LoadImage"):
                src = ln.get("inputs", {}).get("image")
            size = img_size(src) if src else None
            rows.append(dict(pid=pid, secs=secs, R=R, src=src, size=size,
                             batch=inp.get("batch_size"),
                             tmp=inp.get("temporal_overlap")))
    rows.sort(key=lambda r: r["secs"])
    print("最近 %d 次带 SeedVR2 的执行" % len(rows))
    print("%-9s %-8s %-13s %-8s %-9s %-9s %s" % (
        "耗时s", "R(短边)", "输入图", "输出MP", "s/MP", "batch", "文件"))
    for r in rows[-30:]:
        if r["size"]:
            w, h = r["size"]
            long_edge = int(r["R"] * max(w, h) / min(w, h))
            mp = r["R"] * long_edge / 1e6
            print("%-9.1f %-8d %-13s %-8.2f %-9.2f %-9s %s" % (
                r["secs"], r["R"], "%dx%d" % (w, h), mp, r["secs"] / mp,
                r["batch"], r["src"]))
        else:
            print("%-9.1f %-8d %-13s %-8s %-9s %-9s %s" % (
                r["secs"], r["R"], "?", "?", "?", r["batch"], r["src"]))


if __name__ == "__main__":
    sys.exit(main())
