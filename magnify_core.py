# -*- coding: utf-8 -*-
"""
ComfyUI_magnify 核心算法（不 import ComfyUI，可在任何有 torch 的环境单独测试）

职责划分：
    plan_tiles()    —— 纯整数几何：网格、块坐标、超采短边 R、模型输入尺寸
    split_tiles()   —— 按计划从原图切块（不产生画布，不重采样）
    merge_tiles()   —— 带归一化羽化权重的加权合成（取代 TTP_Image_Assy）
    render_preview()—— 缩略图上画块框与编号
    plan_info()     —— 人类可读的计划文本

几何约定（重要）：
    * 分块几何在 **原图空间** 计算，块尺寸恒定 -> 可以直接 stack 成一个 batch。
    * 画布坐标 = 原图坐标 × scale，只在合成时用（画布从不真实材料化）。
    * overlap 以 **画布像素** 计，换算到原图空间是 overlap / scale。
    * R 是「模型渲染的短边」，由块在画布空间的短边推出，供 SeedVR2 的 resolution 使用。
"""

import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None

# ------------------------------------------------------------------ 预设
# 用户选的是「列 × 行」（当前图片方向下的所见即所得），内部再按横竖构图换算成
# (长边块数, 短边块数)。这样 1x4（1 列 4 行）与 4x1（4 列 1 行）是两种不同切法，
# 而不是互为镜像的同一个东西。
PRESETS = {
    "1x4": (1, 4),
    "2x3": (2, 3),
    "3x3": (3, 3),
    "3x2": (3, 2),
    "4x1": (4, 1),
}
AUTO_CANDIDATES = [(4, 1), (3, 2), (3, 3)]
PRESET_NAMES = ["auto", "1x4", "2x3", "3x3", "3x2", "4x1"]
RESIZE_METHODS = ["bicubic", "lanczos", "bilinear", "area"]

SQ6 = math.sqrt(6.0)    # 2.4495  4x1 <-> 3x2 的天然分界
SQ15 = math.sqrt(1.5)   # 1.2247  3x2 <-> 3x3 的天然分界


# ------------------------------------------------------------------ 选择
def tile_aspect(r, long_split, short_split):
    """分块后的瓦片长宽比 = (W/cols)/(H/rows) = r * rows / cols。"""
    return r * short_split / long_split


def choose_pattern(r, tol=0.10):
    """r = 长边/短边 (>=1) -> (长边块数, 短边块数)。

    规则：瓦片长宽比越接近 1 越好；在容差内优先选块数最少的。
        score(L,S) = min(a, 1/a),  a = r * S / L
    先取最高分 S*，再在 score >= S*/(1+tol) 的候选里取块数最少者。
    tol=0 时分界正好落在 sqrt(6)=2.449 与 sqrt(1.5)=1.225 上。
    """
    cands = []
    for L, S in AUTO_CANDIDATES:
        a = tile_aspect(r, L, S)
        score = min(a, 1.0 / a)
        cands.append((score, L * S, L, S))
    best = max(c[0] for c in cands)
    allow = best / (1.0 + max(0.0, tol))
    pool = [c for c in cands if c[0] >= allow - 1e-12]
    pool.sort(key=lambda c: (c[1], -c[0]))
    return (pool[0][2], pool[0][3])


def implied_thresholds(tol=0.10):
    """扫描 r 给出规则实际的分界点，便于和手调阈值对齐。"""
    out, prev, r = [], None, 1.0
    while r < 8.0:
        pat = choose_pattern(r, tol)
        if prev is not None and pat != prev:
            out.append((round(r, 3), prev, pat))
        prev = pat
        r += 0.001
    return out


# ------------------------------------------------------------------ 一维切块
def _axis_tiles(total, count, overlap):
    """把 total 切成 count 块，块长恒定、相邻重叠 >= overlap。

    返回 (tile_len, [start...])。块长恒定是 torch.stack 的前提。
    起点用 uniform step 排布（i=0 与最后一块贴边），避免 TTP 那种「末块被
    反向吸附」导致的非均匀步长。
    """
    count = max(1, int(count))
    if count <= 1:
        return total, [0]
    t = int(math.ceil((total + (count - 1) * overlap) / float(count)))
    t = max(1, min(t, total))
    step = (total - t) / float(count - 1)
    starts = [int(round(i * step)) for i in range(count)]
    starts[0] = 0
    starts[-1] = total - t
    return t, starts


# ------------------------------------------------------------------ 计划
def plan_tiles(src_w, src_h, scale=2.0, preset="auto", tolerance=0.10,
               overlap=64, supersample=0.20, multiple_of=16,
               max_tile_mp=4.0, max_tile_edge=2560, min_tile_src=192, max_tiles=9,
               model_mode="size", model_scale=4, resize_method="bicubic",
               canvas_multiple=8, tiling=True):
    """完整出图计划，返回 dict（可直接作为 ComfyUI 自定义类型传递）。

    参数
        scale        最终输出 = 原图 × scale
        preset       分块形态；"auto" 时按长宽比自动选
        tolerance    预设切换容差（0~0.5），越大越倾向少块
        overlap      重叠，**画布像素**
        supersample  超采样比例（0.2 = 20%）
        multiple_of  R 的对齐粒度（SeedVR2 的 DivisiblePad 是 16）
        max_tile_mp  单块渲染像素上限（显存预算）
        max_tile_edge 单块渲染长边上限
        min_tile_src 原图块短边下限，防止切得过碎
        max_tiles    块数硬上限（拼接质量 + 时间成本），默认 9
        model_mode   "size" 尺寸驱动（SeedVR2）/ "scale" 倍率驱动（VOSR2、ESRGAN）
        model_scale  model_mode="scale" 时模型的整数倍率
    """
    warn = []
    src_w, src_h = int(src_w), int(src_h)
    scale = float(scale)
    overlap = int(overlap)
    supersample = float(supersample)

    # 画布尺寸：对齐到 canvas_multiple（8），对扩散/超分模型都友好
    out_w = int(round(src_w * scale / float(canvas_multiple))) * canvas_multiple
    out_h = int(round(src_h * scale / float(canvas_multiple))) * canvas_multiple
    out_w, out_h = max(canvas_multiple, out_w), max(canvas_multiple, out_h)

    # ---- tiling = false：整图直通。1 块、不裁、不拼，但 R 仍按"一张图"算，
    #      这样尺寸驱动的模型依旧能按超采比例放整图。
    if not tiling:
        sw, sh = src_w, src_h
        pwarn = []
        if model_mode == "scale":
            ms = max(1, int(model_scale))
            iw = max(2, (int(round(out_w * (1.0 + supersample) / ms)) // 2) * 2)
            ih = max(2, (int(round(out_h * (1.0 + supersample) / ms)) // 2) * 2)
            resolution, Rl = 0, 0
            mp = iw * ih * (ms ** 2) / 1e6
        else:
            iw, ih = sw, sh
            base = min(sw, sh) * scale
            Rs = max(multiple_of, int(math.ceil(
                base * (1.0 + supersample) / multiple_of)) * multiple_of)
            Rl = max(16, int(round(
                Rs * max(sw, sh) / float(min(sw, sh)) / 2.0)) * 2)
            resolution = int(Rs)
            mp = Rs * Rl / 1e6
        if mp > max_tile_mp:
            pwarn.append("tiling = false: 整图一次过模型，单块 %.2f MP 超出 "
                         "max_tile_mp=%.2f MP" % (mp, max_tile_mp))
        if max(out_w, out_h) > 16384:
            pwarn.append("输出长边 %d 超过 16384，多数模型不支持" % max(out_w, out_h))
        return dict(
            src_w=src_w, src_h=src_h, out_w=out_w, out_h=out_h, scale=scale,
            pattern="1x1", cols=1, rows=1, k=1, passthrough=True, tiling=False,
            tile_w=sw, tile_h=sh, tile_cw=out_w, tile_ch=out_h,
            xs=[0], ys=[0],
            src_rects=[(0, 0, sw, sh)], canvas_rects=[(0, 0, out_w, out_h)],
            overlap=int(overlap), supersample=supersample, multiple_of=int(multiple_of),
            resolution=resolution, R_short=resolution, R_long=int(Rl),
            render_mp=float(mp),
            max_tiles=int(max_tiles), max_tile_mp=float(max_tile_mp),
            model_mode=model_mode, model_scale=int(model_scale),
            input_w=iw, input_h=ih, resize_method=resize_method,
            tolerance=float(tolerance), n_tiles=1, warnings=pwarn,
        )

    landscape = out_w >= out_h
    r = max(out_w, out_h) / float(min(out_w, out_h))

    if preset and preset != "auto":
        pc, pr = PRESETS[str(preset)]
        # 列×行 -> (长边块数, 短边块数)
        L, S = (pc, pr) if landscape else (pr, pc)
        pattern = "%dx%d" % (pc, pr)
    else:
        L, S = choose_pattern(r, tolerance)
        pattern = f"{L}x{S}" if landscape else f"{S}x{L}"

    # 重叠从画布空间换算到原图空间（至少 1px，否则无法羽化）
    ov_src = max(1, int(round(overlap / scale))) if overlap > 0 else 0

    # 密度升级：渲染尺寸超预算就整倍数加密（瓦片长宽比不变），但块数不许超过 max_tiles
    k_list = (1, 2, 3, 4, 5, 6, 8, 10, 12)
    best = None
    for k in k_list:
        cols = (L * k) if landscape else (S * k)
        rows = (S * k) if landscape else (L * k)
        sw, xs = _axis_tiles(src_w, cols, ov_src)
        sh, ys = _axis_tiles(src_h, rows, ov_src)
        base = min(sw, sh) * scale                     # 块短边（画布空间）
        Rs = int(math.ceil(base * (1.0 + supersample) / multiple_of)) * multiple_of
        Rs = max(Rs, multiple_of)
        Rl = max(16, int(round(Rs * max(sw, sh) / float(min(sw, sh)) / 2.0)) * 2)
        mp = Rs * Rl / 1e6
        if cols * rows > max_tiles:
            if best is None:
                break                    # 连基础形态都超上限，交给下面的兜底统一说明
            warn.append(
                "块数上限 max_tiles=%d 已到（再加密就是 %d×%d=%d 块），"
                "当前 %d 块每块 %.2f MP" % (max_tiles, cols, rows, cols * rows,
                                            best["cols"] * best["rows"],
                                            best["mp"]))
            break
        ok = (mp <= max_tile_mp) and (max(Rs, Rl) <= max_tile_edge)
        best = dict(k=k, cols=cols, rows=rows, sw=sw, sh=sh, xs=xs, ys=ys,
                    Rs=Rs, Rl=Rl, mp=mp)
        if ok:
            break
        if min(sw, sh) < min_tile_src:
            # 再加密会让每块的真实信息少于下限，宁可超预算
            warn.append(
                "加密到 k=%d 时原图块短边仅 %dpx < min_tile_src=%d，已停止加密"
                "（当前每块 %.2f MP，可能超出显存预算）" % (k, min(sw, sh), min_tile_src, mp))
            break
    if best is None:
        # 连最稀的 k=1 都超过 max_tiles（用户把上限设得比基础形态还小）：
        # 退回基础形态出图，并说清楚为什么没遵守上限。
        cols0 = L if landscape else S
        rows0 = S if landscape else L
        sw0, xs0 = _axis_tiles(src_w, cols0, ov_src)
        sh0, ys0 = _axis_tiles(src_h, rows0, ov_src)
        base0 = min(sw0, sh0) * scale
        Rs0 = max(multiple_of, int(math.ceil(
            base0 * (1.0 + supersample) / multiple_of)) * multiple_of)
        Rl0 = max(16, int(round(
            Rs0 * max(sw0, sh0) / float(min(sw0, sh0)) / 2.0)) * 2)
        best = dict(k=1, cols=cols0, rows=rows0, sw=sw0, sh=sh0, xs=xs0, ys=ys0,
                    Rs=Rs0, Rl=Rl0, mp=Rs0 * Rl0 / 1e6)
        warn.append("max_tiles=%d 比基础形态 %dx%d=%d 块还小，已按 %d 块出图"
                    % (int(max_tiles), cols0, rows0, cols0 * rows0, cols0 * rows0))

    cols, rows, sw, sh = best["cols"], best["rows"], best["sw"], best["sh"]

    # ---- 原图矩形 -> 画布矩形（首末块贴边，保证首尾对齐画布边界）
    src_rects, canvas_rects = [], []
    for i, sx in enumerate(best["xs"]):
        for j, sy in enumerate(best["ys"]):
            src_rects.append((sx, sy, sw, sh))
            cx0 = 0 if i == 0 else int(round(sx * scale))
            cy0 = 0 if j == 0 else int(round(sy * scale))
            cx1 = out_w if i == cols - 1 else int(round((sx + sw) * scale))
            cy1 = out_h if j == rows - 1 else int(round((sy + sh) * scale))
            canvas_rects.append((cx0, cy0, max(1, cx1 - cx0), max(1, cy1 - cy0)))
    # 让 canvas_rects 与 src_rects 一一对应（画布空间按列/行排序）
    order = sorted(range(len(src_rects)),
                   key=lambda n: (src_rects[n][1], src_rects[n][0]))
    src_rects = [src_rects[n] for n in order]
    canvas_rects = [canvas_rects[n] for n in order]

    # ---- 模型输入尺寸
    if model_mode == "scale":
        ms = max(1, int(model_scale))
        iw = int(round(min(canvas_rects[0][2], out_w) * (1.0 + supersample) / ms))
        ih = int(round(min(canvas_rects[0][3], out_h) * (1.0 + supersample) / ms))
        iw = max(2, (iw // 2) * 2)
        ih = max(2, (ih // 2) * 2)
        resolution = 0        # 倍率驱动模型不需要 resolution
    else:
        iw, ih = sw, sh
        resolution = int(best["Rs"])

    # ---- 告警
    base_short = min(sw, sh) * scale
    if best["mp"] > max_tile_mp:
        warn.append("受 max_tiles=%d 限制只能用 %d 块，每块 %.2f MP 超出预算 %.2f MP："
                    "显存可能不够，要么调高 max_tiles、要么降低 scale"
                    % (int(max_tiles), cols * rows, best["mp"], max_tile_mp))
    if model_mode == "size" and resolution <= base_short:
        warn.append("超采短边 R=%d <= 块短边 %d：模型不会真正超采，请提高 supersample"
                    % (resolution, base_short))
    if model_mode == "scale" and min(iw, ih) > min(sw, sh):
        warn.append("倍率驱动模式下模型输入(%dx%d)比原图块(%dx%d)还大，"
                    "这部分像素是插值出来的" % (iw, ih, sw, sh))
    if iw * ih * (model_scale if model_mode == "scale" else 1) ** 2 > 4e7:
        warn.append("单块输出过大，注意显存")
    if overlap * 2 > min(canvas_rects[0][2], canvas_rects[0][3]):
        warn.append("重叠 %dpx 超过块短边的 1/2，浪费算力" % overlap)
    if cols * rows > 64:
        warn.append("共 %d 块，耗时可能很长" % (cols * rows))
    if out_w * out_h / 1e6 > 120:
        warn.append("最终输出 %.0f MP，合成阶段会占用大量内存" % (out_w * out_h / 1e6))

    return dict(
        src_w=src_w, src_h=src_h, out_w=out_w, out_h=out_h, scale=scale,
        pattern=pattern, cols=cols, rows=rows, k=best["k"],
        passthrough=False, tiling=True,
        tile_w=sw, tile_h=sh, tile_cw=canvas_rects[0][2], tile_ch=canvas_rects[0][3],
        xs=list(best["xs"]), ys=list(best["ys"]),
        src_rects=src_rects, canvas_rects=canvas_rects,
        overlap=overlap, supersample=supersample, multiple_of=int(multiple_of),
        resolution=resolution, R_short=resolution, R_long=int(best["Rl"]),
        render_mp=float(best["mp"]),
        max_tiles=int(max_tiles), max_tile_mp=float(max_tile_mp),
        model_mode=model_mode, model_scale=int(model_scale),
        input_w=iw, input_h=ih, resize_method=resize_method,
        tolerance=float(tolerance), n_tiles=cols * rows, warnings=warn,
    )


# ------------------------------------------------------------------ 缩放
def _pil_lanczos(x, w, h):
    """逐通道 PIL 'F' 模式 LANCZOS（浮点，不经过 8bit 量化）。x: [H,W,C] CPU float32。"""
    arr = x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
    chans = []
    for c in range(arr.shape[2]):
        im = Image.fromarray(np.ascontiguousarray(arr[..., c], dtype=np.float32), mode="F")
        im = im.resize((int(w), int(h)), Image.LANCZOS)
        chans.append(np.asarray(im, dtype=np.float32))
    out = np.stack(chans, -1)
    return torch.from_numpy(out)


def resize_tile(x, w, h, method="bicubic"):
    """x: [H,W,C] float -> [h,w,C]。bicubic/bilinear/area 走 torch（float、支持 GPU），
    lanczos 走 PIL 'F'（float，但会切到 CPU）。"""
    w, h = int(w), int(h)
    if x.shape[0] == h and x.shape[1] == w:
        return x
    if method == "lanczos":
        out = _pil_lanczos(x, w, h)
        return out.to(device=x.device, dtype=x.dtype)
    if method == "area":
        mode, aa = "area", False
    elif method == "bilinear":
        mode, aa = "bilinear", True
    else:
        mode, aa = "bicubic", True
    down = (h < x.shape[0]) or (w < x.shape[1])
    t = x.movedim(-1, 0).unsqueeze(0)
    out = F.interpolate(t, size=(h, w), mode=mode, antialias=bool(aa and down))
    return out.squeeze(0).movedim(0, -1)


# ------------------------------------------------------------------ 切块
def split_tiles(image, plan):
    """image: [N,H,W,C] -> list[N] of [input_h,input_w,C]（尺寸恒定，可直接 stack）。

    model_mode="size" 时**完全不重采样**，直接裁原图（用户的本意）。
    model_mode="scale" 时按 (画布块×(1+超采)/倍率) 把块缩到模型输入尺寸。
    """
    iw, ih = plan["input_w"], plan["input_h"]
    method = plan.get("resize_method", "bicubic")
    out = []
    for (sx, sy, sw, sh) in plan["src_rects"]:
        sx = max(0, min(sx, image.shape[2] - 1))
        sy = max(0, min(sy, image.shape[1] - 1))
        crop = image[:, sy:sy + sh, sx:sx + sw, :]
        if (sw, sh) != (iw, ih):
            crop = torch.stack([resize_tile(crop[n], iw, ih, method)
                                for n in range(crop.shape[0])], 0)
        out.append(crop[0])
    return out


# ------------------------------------------------------------------ 权重
def _axis_ramp(n, ov_start, ov_end, power=1.0):
    """一维羽化窗：只在有邻居的一侧渐变，0 -> 1（余弦），power>1 更锐。"""
    m = np.ones(n, np.float32)
    if ov_start > 0:
        t = (np.arange(ov_start, dtype=np.float32) + 0.5) / ov_start
        m[:ov_start] = 0.5 - 0.5 * np.cos(np.pi * t)
    if ov_end > 0:
        t = (np.arange(ov_end, dtype=np.float32) + 0.5) / ov_end
        m[n - ov_end:] = 0.5 + 0.5 * np.cos(np.pi * t)
    if power != 1.0:
        m = m ** float(power)
    return m


def tile_weight(plan, idx, power=1.0):
    """第 idx 块的 2D 权重（画布空间尺寸）。权重只需相对正确，合成时会归一化。"""
    canvas = plan["canvas_rects"][idx]
    xs, ys = plan["xs"], plan["ys"]
    tw, th = plan["tile_w"], plan["tile_h"]
    scale = plan["scale"]
    x, y, w, h = canvas
    i, j = idx % plan["cols"], idx // plan["cols"]
    ov_l = 0 if i == 0 else max(0, int(round((xs[i - 1] + tw - xs[i]) * scale)))
    ov_r = 0 if i == plan["cols"] - 1 else max(0, int(round((xs[i] + tw - xs[i + 1]) * scale)))
    ov_t = 0 if j == 0 else max(0, int(round((ys[j - 1] + th - ys[j]) * scale)))
    ov_b = 0 if j == plan["rows"] - 1 else max(0, int(round((ys[j] + th - ys[j + 1]) * scale)))
    wx = _axis_ramp(w, min(ov_l, w), min(ov_r, w), power)
    wy = _axis_ramp(h, min(ov_t, h), min(ov_b, h), power)
    return wy[:, None] * wx[None, :]


# ------------------------------------------------------------------ 合成
def merge_tiles(tiles, plan, blend="feather", feather_power=1.0,
                color_match="off", auto_crop=True):
    """tiles: list of [h_i,w_i,C]（模型输出，尺寸任意）-> [out_h,out_w,C]。

    逐块：先对齐到画布矩形（必要时裁掉模型多吐的边），再加权累加，最后除以权重和。
    权重严格归一化，因此边缘不会被压暗（自检 D 验证过）。
    """
    out_w, out_h = plan["out_w"], plan["out_h"]
    rects = plan["canvas_rects"]
    if plan.get("passthrough"):
        # tiling = false：模型给什么就是什么，不裁不拼
        return tiles[0].float() if len(tiles) else torch.zeros(
            (out_h, out_w, 3), dtype=torch.float32)
    if len(tiles) != len(rects):
        raise ValueError("分块数量不匹配：模型返回 %d 块，计划需要 %d 块"
                         % (len(tiles), len(rects)))
    first = tiles[0]
    c = first.shape[-1]
    acc = torch.zeros((out_h, out_w, c), dtype=torch.float32, device=first.device)
    wsum = torch.zeros((out_h, out_w, 1), dtype=torch.float32, device=first.device)
    method = plan.get("resize_method", "bicubic")

    for idx, (tile, (cx, cy, cw, ch)) in enumerate(zip(tiles, rects)):
        if auto_crop:
            h, w = tile.shape[0], tile.shape[1]
            want = cw / float(ch)
            if w > 0 and h > 0 and abs((w / float(h)) / want - 1.0) > 0.02:
                # 模型输出的长宽比不对（例如 DivisiblePad 补了黑边），先按目标比例居中裁
                if w / float(h) > want:
                    nw = max(1, int(round(h * want)))
                    x0 = (w - nw) // 2
                    tile = tile[:, x0:x0 + nw]
                else:
                    nh = max(1, int(round(w / want)))
                    y0 = (h - nh) // 2
                    tile = tile[y0:y0 + nh, :]
        tile = resize_tile(tile, cw, ch, method).float()

        if blend == "hard":
            # 硬拼：后块直接覆盖前块（只用于对比/排错，正常请用 feather）
            acc[cy:cy + ch, cx:cx + cw] = tile
            wsum[cy:cy + ch, cx:cx + cw] = 1.0
            continue

        if color_match == "overlap_mean":
            seen = wsum[cy:cy + ch, cx:cx + cw, 0] > 1e-6
            if bool(seen.any()):
                ref = acc[cy:cy + ch, cx:cx + cw] / torch.clamp(
                    wsum[cy:cy + ch, cx:cx + cw], min=1e-6)
                delta = (ref[seen] - tile[seen]).mean(dim=0)
                tile = tile + delta.view(1, 1, -1)

        if blend == "average":
            wt = torch.ones((ch, cw), dtype=torch.float32, device=tile.device)
        else:
            wt = torch.from_numpy(tile_weight(plan, idx, feather_power)).to(
                device=tile.device, dtype=torch.float32)
        acc[cy:cy + ch, cx:cx + cw] += tile * wt.unsqueeze(-1)
        wsum[cy:cy + ch, cx:cx + cw] += wt.unsqueeze(-1)

    return torch.clamp(acc / torch.clamp(wsum, min=1e-8), 0.0, 1.0)


# ------------------------------------------------------------------ 预览
_PALETTE = [(255, 60, 60), (60, 200, 255), (255, 210, 60), (90, 255, 120),
            (220, 120, 255), (255, 140, 40), (120, 160, 255), (200, 255, 60)]


def render_preview(image, plan, max_side=1280):
    """在缩略图上画块框与编号，返回 [1,H,W,3]。image: [N,H,W,C]。"""
    img = image[0].detach().float().cpu().clamp(0, 1)
    h, w = img.shape[0], img.shape[1]
    k = min(1.0, max_side / float(max(w, h)))
    if k < 1.0:
        img = resize_tile(img, max(1, int(round(w * k))), max(1, int(round(h * k))),
                          "bilinear")
    arr = (img.numpy() * 255.0 + 0.5).astype(np.uint8)
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    pil = Image.fromarray(arr[..., :3], mode="RGB")
    draw = ImageDraw.Draw(pil)
    sx = pil.width / float(plan["src_w"])
    sy = pil.height / float(plan["src_h"])
    lw = max(2, int(round(pil.width / 320.0)))
    try:
        font = ImageFont.load_default(size=max(12, int(round(pil.width / 60.0))))
    except TypeError:            # 老 Pillow 没有 size 参数
        font = ImageFont.load_default()
    for idx, (cx, cy, cw, ch) in enumerate(plan["src_rects"]):
        x0, y0 = cx * sx, cy * sy
        x1, y1 = (cx + cw) * sx, (cy + ch) * sy
        col = _PALETTE[idx % len(_PALETTE)]
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=col, width=lw)
        label = "%d/%d" % (idx + 1, plan["n_tiles"])
        tx, ty = x0 + lw + 3, y0 + lw + 2
        try:
            box = draw.textbbox((tx, ty), label, font=font)
        except Exception:
            box = (tx, ty, tx + 8 * len(label), ty + 12)
        draw.rectangle([box[0] - 3, box[1] - 2, box[2] + 3, box[3] + 2], fill=(0, 0, 0))
        draw.text((tx, ty), label, fill=col, font=font)
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0)[None]


# ------------------------------------------------------------------ 报告
def plan_info(plan):
    """人类可读的计划文本，直接给节点的 info 输出。"""
    if plan.get("passthrough"):
        lines = [
            "输出      %d × %d  (%.1f MP, ×%.2f)" % (
                plan["out_w"], plan["out_h"],
                plan["out_w"] * plan["out_h"] / 1e6, plan["scale"]),
            "tiling = false  ->  passthrough (whole image, no split / no merge)",
            "输入      %d × %d" % (plan["src_w"], plan["src_h"]),
        ]
        if plan["model_mode"] == "size":
            lines.append("超采短边  R = %d   (对齐 %d, 单块 %.2f MP, 长边约 %d)" % (
                plan["resolution"], plan["multiple_of"], plan["render_mp"],
                plan["R_long"]))
            lines.append("接模型    SeedVR2VideoUpscaler.resolution = %d"
                         % plan["resolution"])
        else:
            lines.append("模型输入  %d × %d  ×%d 倍率  (超采 %.0f%%)" % (
                plan["input_w"], plan["input_h"], plan["model_scale"],
                plan["supersample"] * 100))
        if plan["warnings"]:
            lines.append("")
            for w in plan["warnings"]:
                lines.append("⚠ " + w)
        return "\n".join(lines)

    lines = [
        "输出      %d × %d  (%.1f MP, ×%.2f)" % (
            plan["out_w"], plan["out_h"], plan["out_w"] * plan["out_h"] / 1e6, plan["scale"]),
        "网格      %s  ->  %d × %d = %d 块  (k=%d, 块数上限 %d)" % (
            plan["pattern"], plan["cols"], plan["rows"], plan["n_tiles"], plan["k"],
            plan["max_tiles"]),
        "块(原图)  %d × %d   块(画布) %d × %d" % (
            plan["tile_w"], plan["tile_h"], plan["tile_cw"], plan["tile_ch"]),
        "重叠      %d px(画布) = %.1f px(原图)" % (
            plan["overlap"], plan["overlap"] / plan["scale"]),
    ]
    if plan["model_mode"] == "size":
        lines.append("超采短边  R = %d   (对齐 %d, 每块 %.2f MP, 长边约 %d)" % (
            plan["resolution"], plan["multiple_of"], plan["render_mp"], plan["R_long"]))
        lines.append("接模型    SeedVR2VideoUpscaler.resolution = %d" % plan["resolution"])
    else:
        lines.append("模型输入  %d × %d  ×%d 倍率  (超采 %.0f%%)" % (
            plan["input_w"], plan["input_h"], plan["model_scale"],
            plan["supersample"] * 100))
    lines.append("重合检查  每点最少覆盖 1 次、最多 4 次（羽化归一化）")
    if plan["warnings"]:
        lines.append("")
        for w in plan["warnings"]:
            lines.append("⚠ " + w)
    return "\n".join(lines)
