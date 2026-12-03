# -*- coding: utf-8 -*-
"""把 UI 格式工作流转成 /prompt 的 API 格式并真的跑一遍（用来验证示例工作流能开箱即用）。

用法：python tools\\ui_to_api.py <workflow.json> [--dry]
"""
import json
import os
import sys
import time
import urllib.request

HOST = os.environ.get("MAGNIFY_HOST", "http://127.0.0.1:8189")


def fetch_info():
    with urllib.request.urlopen(HOST + "/object_info", timeout=120) as r:
        return json.load(r)


def spec_inputs(info, ntype):
    d = info[ntype]
    req = d.get("input", {}).get("required", {})
    opt = d.get("input", {}).get("optional", {})
    order = d.get("input_order", {})
    names = list(order.get("required", list(req))) + list(order.get("optional", list(opt)))
    out = []
    for name in names:
        s = req.get(name) or opt.get(name)
        t = s[0]
        meta = s[1] if len(s) > 1 else {}
        widget = isinstance(t, list) or t in ("INT", "FLOAT", "STRING", "BOOLEAN", "COMBO")
        if meta.get("forceInput"):
            widget = False
        out.append((name, t, meta, widget))
    return out


def convert(wf, info):
    nodes = {n["id"]: n for n in wf["nodes"] if n["type"] != "Note"}
    # link_id -> (src_id, src_slot)
    links = {}
    for L in wf["links"]:
        lid, src, src_slot, dst, dst_slot, ltype = L
        links[lid] = (src, src_slot)

    prompt = {}
    for nid, n in nodes.items():
        ins = {}
        vals = list(n.get("widgets_values") or [])
        vi = 0
        for name, t, meta, widget in spec_inputs(info, n["type"]):
            if widget:
                if vi < len(vals):
                    ins[name] = vals[vi]
                vi += 1
                if meta.get("control_after_generate") or name in ("seed", "noise_seed"):
                    vi += 1          # 跳过"生成后控制"那一格（前端对 seed 类名字会自动加）
            else:
                slot = next((i for i, it in enumerate(n["inputs"]) if it["name"] == name), None)
                link = n["inputs"][slot]["link"] if slot is not None else None
                if link is not None and link in links:
                    src, src_slot = links[link]
                    ins[name] = [str(src), src_slot]
        prompt[str(nid)] = {"class_type": n["type"], "inputs": ins}
    return {"prompt": prompt, "client_id": "ui_to_api"}


def main():
    path = sys.argv[1]
    with open(path, encoding="utf-8") as f:
        wf = json.load(f)
    info = fetch_info()
    body = convert(wf, info)
    if "--dry" in sys.argv:
        print(json.dumps(body, ensure_ascii=False, indent=1))
        return
    data = json.dumps(body).encode()
    req = urllib.request.Request(HOST + "/prompt", data=data,
                                 headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    pid = r["prompt_id"]
    print("prompt_id", pid)
    t0 = time.time()
    while time.time() - t0 < 3600:
        try:
            h = json.loads(urllib.request.urlopen("%s/history/%s" % (HOST, pid), timeout=60).read())
        except urllib.error.HTTPError as e:
            raise SystemExit("/history HTTP %s" % e.code)
        if pid in h:
            e = h[pid]
            st = e.get("status", {})
            if st.get("completed") or st.get("status_str") == "error":
                print("耗时 %.1f s  status=%s" % (time.time() - t0, st.get("status_str")))
                if st.get("status_str") == "error":
                    for m in st.get("messages", []):
                        print("  !!", m)
                for nid2, o in (e.get("outputs") or {}).items():
                    if isinstance(o, dict) and o.get("text"):
                        print("  [%s] %s" % (nid2, o["text"][-1].replace("\n", "\n        ")))
                    if isinstance(o, dict) and o.get("images"):
                        print("  [%s] %s" % (nid2, [i["filename"] for i in o["images"]]))
                return
        time.sleep(1.0)
    raise SystemExit("超时")


if __name__ == "__main__":
    main()
