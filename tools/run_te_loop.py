# -*- coding: utf-8 -*-
"""验证「逐块喂 TE-Speed SeedVR2」是否可行、以及到底能快多少。

思路：TE 的集成节点把 batch 当成视频帧，多块一起喂必然串味。
所以这里绕开它：把块拆成文件，一块一次 /prompt，每次 batch=1。
最后把 N 张结果重新组 batch，配同一份 plan 交给 MagnifyMerge。

三个阶段：
  A  MagnifyTile 切块 -> SaveImage 落盘（N 张）
  B  逐块 LoadImage -> TESpeedSeedVR2Integrated -> SaveImage（N 次，各计耗时）
  C  原始图 -> MagnifyTile 取 plan；N 张结果 -> ImageBatch 串起来 -> MagnifyMerge

用法：
  python tools/run_te_loop.py [图片名] [倍率]
"""
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import magnify_core as core  # noqa: E402

HOST = os.environ.get("MAGNIFY_HOST", "http://127.0.0.1:8189")
COMFY = os.environ.get("COMFY_ROOT", r"D:\ComfyUI-aki-v3\ComfyUI")
INPUT_DIR = os.path.join(COMFY, "input")
OUTPUT_DIR = os.path.join(COMFY, "output")

IMG = sys.argv[1] if len(sys.argv) > 1 else "magnify_probe_src.png"
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0
DIT = os.environ.get("TESPEED_DIT", "seedvr2_3b_int8_convrot.safetensors")
TAG = "te_loop_%d" % int(time.time() % 100000)

TILE_ARGS = dict(
    tiling=True,
    scale=SCALE,
    grid_preset="auto",
    tolerance=0.10,
    overlap=64,
    supersample=0.20,
    multiple_of=16,
    max_tile_mp=6.0,
    max_tile_edge=2560,
    max_tiles=9,
    min_tile_src=192,
    model_mode="size",
    model_scale=4,
    resize_method="bicubic",
    preview=False,
)


def post(prompt):
    body = json.dumps({"prompt": prompt, "client_id": "magnify-te-loop"}).encode()
    req = urllib.request.Request(
        HOST + "/prompt", data=body, headers={"Content-Type": "application/json"}
    )
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


def wait(pid, timeout=1800):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            raw = urllib.request.urlopen("%s/history/%s" % (HOST, pid), timeout=60).read()
        except urllib.error.HTTPError as e:
            raise SystemExit("[%s] /history HTTP %s" % (pid, e.code))
        hist = json.loads(raw)
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("completed") or status.get("status_str") == "error":
                if status.get("status_str") == "error":
                    for m in status.get("messages", []):
                        print("   !!", m)
                return entry, time.time() - t0
        time.sleep(1.0)
    raise SystemExit("[%s] 超时" % pid)


def images_of(entry, node_id):
    return entry.get("outputs", {}).get(node_id, {}).get("images", [])


def to_input(name):
    """把 output 目录里的文件复制到 input，供 LoadImage 读取。"""
    src = os.path.join(OUTPUT_DIR, name)
    dst = os.path.join(INPUT_DIR, name)
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copyfile(src, dst)
    return name


def run(name, prompt):
    r = post(prompt)
    pid = r["prompt_id"]
    entry, dt = wait(pid)
    print("[%s] %6.1f s  status=%s" % (name, dt, entry.get("status", {}).get("status_str")))
    return entry, dt


def main():
    sw, sh = Image.open(os.path.join(INPUT_DIR, IMG)).size
    plan_kwargs = dict(TILE_ARGS)
    plan_kwargs["preset"] = plan_kwargs.pop("grid_preset")
    plan_kwargs.pop("preview", None)
    plan = core.plan_tiles(sw, sh, **plan_kwargs)
    r_short, r_long = plan["resolution"], plan["R_long"]
    print("   原图 %d×%d  分块 %dx%d = %d 块  R=%d  长边 %d  %.2f MP/块"
          % (sw, sh, plan["cols"], plan["rows"], plan["n_tiles"], r_short, r_long,
             plan["render_mp"]))

    print("== A 切块 ==")
    a = {
        "1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
        "2": {"class_type": "MagnifyTile", "inputs": dict(image=["1", 0], **TILE_ARGS)},
        "3": {
            "class_type": "SaveImage",
            "inputs": {"images": ["2", 0], "filename_prefix": TAG + "_src"},
        },
    }
    ea, dta = run("A.split", a)
    tiles = [im["filename"] for im in images_of(ea, "3")]
    print("   切出 %d 块" % len(tiles))
    if not tiles:
        raise SystemExit("A 阶段没有产出图片")

    print("== B 逐块过 TE ==")
    ups, total = [], 0.0
    for i, fn in enumerate(tiles):
        name = to_input(fn)
        p = {
            "1": {"class_type": "LoadImage", "inputs": {"image": name}},
            "2": {
                "class_type": "TESpeedSeedVR2Loader",
                "inputs": {"dit_name": DIT, "vae_name": "ema_vae_fp16.safetensors"},
            },
            "3": {
                "class_type": "TESpeedSeedVR2Integrated",
                "inputs": {
                    "model": ["2", 0],
                    "vae": ["2", 1],
                    "images": ["1", 0],
                    "max_long_edge": int(r_long),
                    "seed": 42,
                    "steps": 1,
                    "processing_control_value": 0.0,
                    "mode": "speed",
                    "color_correction_method": "lab",
                    "attention_backend": "sage",
                },
            },
            "4": {
                "class_type": "SaveImage",
                "inputs": {"images": ["3", 0], "filename_prefix": TAG + "_up%02d" % i},
            },
        }
        eb, dtb = run("B.tile%d" % i, p)
        files = images_of(eb, "4")
        if files:
            ups.append(files[0]["filename"])
            total += dtb
    print("   B 合计 %.1f s，平均 %.1f s/块" % (total, total / max(1, len(ups))))
    if len(ups) < 2:
        raise SystemExit("B 阶段产出不足")

    print("== C 合成 ==")
    c = {
        "1": {"class_type": "LoadImage", "inputs": {"image": IMG}},
        "2": {"class_type": "MagnifyTile", "inputs": dict(image=["1", 0], **TILE_ARGS)},
    }
    prev = None
    for i, fn in enumerate(ups):
        nid = str(10 + i)
        c[nid] = {"class_type": "LoadImage", "inputs": {"image": to_input(fn)}}
        if prev is None:
            prev = nid
        else:
            bid = "b%d" % i
            c[bid] = {
                "class_type": "ImageBatch",
                "inputs": {"image1": [prev, 0], "image2": [nid, 0]},
            }
            prev = bid
    c["90"] = {
        "class_type": "MagnifyMerge",
        "inputs": {"image": [prev, 0], "plan": ["2", 1], "blend": "feather"},
    }
    c["91"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["90", 0], "filename_prefix": TAG + "_merged"},
    }
    ec, dtc = run("C.merge", c)
    merged = images_of(ec, "91")
    info = ec.get("outputs", {}).get("90", {})
    if isinstance(info, dict):
        txt = info.get("text", [""])
        info = txt[-1] if txt else ""
    print("   合成 %s" % info)
    print()
    print("结果：")
    for f in merged:
        print("  " + os.path.join(OUTPUT_DIR, f["filename"]))
    print("B 阶段 N=%d 总耗时 %.1f s（单块平均 %.1f s）" % (len(ups), total, total / len(ups)))


if __name__ == "__main__":
    main()
