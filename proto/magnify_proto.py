# -*- coding: utf-8 -*-
"""
ComfyUI_magnify 核心算法原型（纯 numpy + Pillow，不 import ComfyUI）
=====================================================================
目的：在任何 ComfyUI 代码落地之前，先把「分块几何 + 超采分辨率 + 羽化合成」
这三件最可能出错的事用数值验证清楚。

包含：
  choose_pattern()  —— 自适应分块预设选择（长边/短边商 -> 预设）
  make_plan()       —— 完整出图计划：网格、块尺寸、块坐标、超采短边 R
  split()           —— 按计划切块（torch 里就是张量切片，这里用 numpy）
  merge()           —— 带羽化权重的加权平均合成（取代 TTP_Image_Assy）
  selftest()        —— 四项自检：几何零误差 / 接缝不可见 / 羽化优于平均 / 权重归一
  report()          —— 常见尺寸的出图计划表 + 与用户原阈值的对比

运行： python magnify_proto.py
"""

import math
import os
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

# ---------------------------------------------------------------- 预设表
# 统一用 (长边块数, 短边块数) 表示，与横竖构图无关 —— 这正是用户说的
# 「不刻意区分宽高」。注意：按这个定义 1x4 与 4x1、2x3 与 3x2 互为镜像，
# 自动选择时只需要 3 个本质不同的形态。
PRESETS = {
    "1x4": (4, 1),
    "2x3": (3, 2),
    "3x3": (3, 3),
    "3x2": (3, 2),   # 与 2x3 在「长边/短边」语义下完全等价
    "4x1": (4, 1),   # 与 1x4 完全等价
}
AUTO_CANDIDATES = [(4, 1), (3, 2), (3, 3)]   # 本质不同的 3 种形态

SQ6 = math.sqrt(6.0)      # 2.4495  4x1 <-> 3x2 的天然分界
SQ15 = math.sqrt(1.5)     # 1.2247  3x2 <-> 3x3 的天然分界


# ---------------------------------------------------------------- 选择逻辑
def tile_aspect(r, long_split, short_split):
    """分块后的瓦片长宽比 = (W/cols)/(H/rows) = r*rows/cols。"""
    return r * short_split / long_split


def choose_pattern(r, tol=0.20, legacy=False):
    """r = 长边/短边 (>=1)。返回 (long_split, short_split)。

    legacy=True 复刻用户原规则：
        r >= 4.0*(1-tol) -> 4x1 ; r <= 1.5*(1-tol) -> 3x3 ; 其余 3x2
    否则用「瓦片长宽比越接近 1 越好 + 容差内优先少块」的评分：
        score(long,short) = min(a, 1/a),  a = r*short/long
        先取 score 最高者 S*，再在 score >= S*/(1+tol) 的候选里选块数最少的。
    """
    if legacy:
        if r >= 4.0 * (1 - tol):
            return (4, 1)
        if r <= 1.5 * (1 - tol):
            return (3, 3)
        return (3, 2)

    cands = []
    for L, S in AUTO_CANDIDATES:
        a = tile_aspect(r, L, S)
        score = min(a, 1.0 / a)
        cands.append((score, L * S, L, S))
    best = max(c[0] for c in cands)
    allow = best / (1.0 + max(0.0, tol))
    pool = [c for c in cands if c[0] >= allow - 1e-12]
    pool.sort(key=lambda c: (c[1], -c[0]))     # 块数最少优先，其次长宽比最好
    return (pool[0][2], pool[0][3])


def implied_thresholds(tol=0.20):
    """扫描 r，给出规则实际产生的分界点（便于与用户手调的阈值对齐）。"""
    out = []
    prev = None
    r = 1.0
    while r < 8.0:
        pat = choose_pattern(r, tol)
        if prev is not None and pat != prev:
            out.append((round(r, 3), prev, pat))
        prev = pat
        r += 0.001
    return out


# ---------------------------------------------------------------- 出图计划
class Plan:
    __slots__ = ("src_w", "src_h", "out_w", "out_h", "scale", "cols", "rows",
                 "tile_w", "tile_h", "xs", "ys", "R", "R_short", "R_long",
                 "overlap", "pattern", "k", "warnings", "super_pct",
                 "multiple_of", "src_rects", "canvas_rects")

    def __repr__(self):
        return (f"<Plan {self.pattern} grid={self.cols}x{self.rows} "
                f"out={self.out_w}x{self.out_h} tile={self.tile_w}x{self.tile_h} "
                f"R={self.R}>")

    @property
    def n_tiles(self):
        return self.cols * self.rows

    @property
    def render_mp(self):
        return self.R_short * self.R_long / 1e6


def _axis_tiles(total, count, overlap):
    """在一维上把 total 切成 count 块，块长恒定、相邻重叠 >= overlap。
    返回 (tile_len, [起点...])。块长恒定是 torch.stack 的前提。"""
    if count <= 1:
        return total, [0]
    t = math.ceil((total + (count - 1) * overlap) / count)
    t = min(t, total)
    step = (total - t) / (count - 1)
    starts = [int(round(i * step)) for i in range(count)]
    starts[0] = 0
    starts[-1] = total - t
    return t, starts


def make_plan(src_w, src_h, scale=2.0, preset="auto", tolerance=0.20,
              overlap=64, super_pct=0.20, multiple_of=16,
              max_render_mp=4.0, max_render_edge=2560, legacy_rule=False,
              min_tile_src=32):
    """完整计划。overlap / max_render_edge 都以「最终画布像素」计。"""
    p = Plan()
    p.warnings = []
    p.overlap = int(overlap)
    p.super_pct = float(super_pct)
    p.multiple_of = int(multiple_of)

    # 画布尺寸 = 原图 * 缩放，并保证 8 的整数倍（扩散模型友好）
    out_w = int(round(src_w * scale / 8.0)) * 8
    out_h = int(round(src_h * scale / 8.0)) * 8
    if out_w < 16 or out_h < 16:
        out_w, out_h = max(16, out_w), max(16, out_h)
        p.warnings.append("输出小于 16px，已钳制")
    p.src_w, p.src_h, p.out_w, p.out_h, p.scale = src_w, src_h, out_w, out_h, scale

    landscape = out_w >= out_h
    r = max(out_w, out_h) / min(out_w, out_h)

    # ---- 形态：手动预设 或 自动
    if preset and preset != "auto":
        L, S = PRESETS[preset]
        p.pattern = preset
    else:
        L, S = choose_pattern(r, tolerance, legacy=legacy_rule)
        p.pattern = f"{L}x{S}" if landscape else f"{S}x{L}"

    # ---- 密度升级：渲染尺寸超过预算就整倍数加密（保持瓦片长宽比不变）
    best = None
    for k in (1, 2, 3, 4, 5, 6, 8):
        cols = L * k if landscape else S * k
        rows = S * k if landscape else L * k
        tw, xs = _axis_tiles(out_w, cols, p.overlap)
        th, ys = _axis_tiles(out_h, rows, p.overlap)
        base = min(tw, th)
        Rs = int(math.ceil(base * (1.0 + super_pct) / multiple_of)) * multiple_of
        Rs = max(Rs, multiple_of)
        aspect = tw / th
        Rl = max(16, int(round(Rs * aspect / 2.0)) * 2)
        if Rs * Rl / 1e6 <= max_render_mp and max(Rs, Rl) <= max_render_edge:
            best = (k, cols, rows, tw, th, xs, ys, Rs, Rl)
            break
        if min(tw, th) / scale < min_tile_src:
            break
    if best is None:
        k = 8
        cols = L * k if landscape else S * k
        rows = S * k if landscape else L * k
        tw, xs = _axis_tiles(out_w, cols, p.overlap)
        th, ys = _axis_tiles(out_h, rows, p.overlap)
        Rs = max(multiple_of, int(math.ceil(min(tw, th) * (1 + super_pct) / multiple_of)) * multiple_of)
        Rl = max(16, int(round(Rs * (tw / th) / 2.0)) * 2)
        best = (k, cols, rows, tw, th, xs, ys, Rs, Rl)
        p.warnings.append("即使加密到 k=8 仍超出渲染预算，请降低缩放或提高预算")

    k, cols, rows, tw, th, xs, ys, Rs, Rl = best
    p.k, p.cols, p.rows = k, cols, rows
    p.tile_w, p.tile_h, p.xs, p.ys = tw, th, xs, ys
    p.R, p.R_short, p.R_long = Rs, Rs, Rl

    # 块坐标（画布空间 / 原图空间）
    p.canvas_rects = [(x, y, tw, th) for y in ys for x in xs]
    src_rects = []
    for (x, y, w, h) in p.canvas_rects:
        sx0 = int(round(x / scale)); sy0 = int(round(y / scale))
        sx1 = int(round((x + w) / scale)); sy1 = int(round((y + h) / scale))
        sx0 = max(0, min(sx0, src_w - 1)); sy0 = max(0, min(sy0, src_h - 1))
        sx1 = max(sx0 + 1, min(sx1, src_w)); sy1 = max(sy0 + 1, min(sy1, src_h))
        src_rects.append((sx0, sy0, sx1 - sx0, sy1 - sy0))
    p.src_rects = src_rects

    # ---- 合理性告警
    if Rs <= min(tw, th):
        p.warnings.append(f"超采短边 R={Rs} <= 块短边 {min(tw, th)}：模型不会真正超采")
    if p.overlap * 2 > min(tw, th):
        p.warnings.append(f"重叠 {p.overlap} 大于块短边的 1/2，浪费算力")
    n = cols * rows
    if n > 24:
        p.warnings.append(f"共 {n} 块，预计耗时很长")
    if out_w * out_h / 1e6 > 100:
        p.warnings.append(f"最终输出 {out_w*out_h/1e6:.0f} MP，可能超内存")
    return p


# ---------------------------------------------------------------- 切块 / 合成
def _axis_mask(n, ov_start, ov_end):
    m = np.ones(n, np.float32)
    if ov_start > 0:
        t = (np.arange(ov_start, dtype=np.float32) + 0.5) / ov_start
        m[:ov_start] = 0.5 - 0.5 * np.cos(np.pi * t)          # 0 -> 1
    if ov_end > 0:
        t = (np.arange(ov_end, dtype=np.float32) + 0.5) / ov_end
        m[n - ov_end:] = (0.5 + 0.5 * np.cos(np.pi * t))      # 1 -> 0
    return m


def tile_weights(plan):
    """每块的 2D 羽化权重。只在「有邻居的那一侧」做渐变，边缘块保持 1。"""
    out = []
    for (x, y, w, h) in plan.canvas_rects:
        i = plan.xs.index(x); j = plan.ys.index(y)
        ov_l = 0 if i == 0 else (plan.xs[i - 1] + plan.tile_w - x)
        ov_r = 0 if i == plan.cols - 1 else (x + w - plan.xs[i + 1])
        ov_t = 0 if j == 0 else (plan.ys[j - 1] + plan.tile_h - y)
        ov_b = 0 if j == plan.rows - 1 else (y + h - plan.ys[j + 1])
        wx = _axis_mask(w, max(0, ov_l), max(0, ov_r))
        wy = _axis_mask(h, max(0, ov_t), max(0, ov_b))
        out.append(np.outer(wy, wx).astype(np.float32))
    return out


def split(img, plan):
    """img: HxWxC float32（画布空间）。返回 [HxWxC] 列表，尺寸恒定。"""
    tiles = []
    for (x, y, w, h) in plan.canvas_rects:
        tiles.append(np.ascontiguousarray(img[y:y + h, x:x + w]))
    return tiles


def merge(tiles, plan, weights=None):
    H, W = plan.out_h, plan.out_w
    C = tiles[0].shape[2]
    acc = np.zeros((H, W, C), np.float32)
    wsum = np.zeros((H, W, 1), np.float32)
    if weights is None:
        weights = tile_weights(plan)
    for t, (x, y, w, h), wt in zip(tiles, plan.canvas_rects, weights):
        acc[y:y + h, x:x + w] += t * wt[..., None]
        wsum[y:y + h, x:x + w] += wt[..., None]
    return acc / np.maximum(wsum, 1e-8)


# ---------------------------------------------------------------- 工具
def pil_resize(arr, size, method="lanczos"):
    """arr: HxWxC float32 in [0,1] -> PIL 缩放（逐通道）。"""
    resample = {"lanczos": Image.LANCZOS, "bicubic": Image.BICUBIC,
                "bilinear": Image.BILINEAR, "nearest": Image.NEAREST}[method]
    chans = []
    for c in range(arr.shape[2]):
        im = Image.fromarray(arr[..., c].astype(np.float32), mode="F")
        try:
            im = im.resize(size, resample)
        except Exception:
            im = im.convert("L").resize(size, resample).convert("F")
        chans.append(np.asarray(im, dtype=np.float32))
    return np.stack(chans, -1)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 1e-12 else 10 * math.log10(1.0 / mse)


def make_test_image(w, h):
    """人造测试图：棋盘(高频) + 斜条纹 + 径向渐变 + 随机噪点。
    高频与条纹跨越块边界，最能暴露接缝/错位。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    cx, cy = w * 0.5, h * 0.5
    rad = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / math.hypot(cx, cy)
    img[:] = (0.5 + 0.45 * rad)[..., None]
    chk = ((xx // 16 + yy // 16) % 2).astype(np.float32)
    img[..., 0] = img[..., 0] * 0.55 + chk * 0.45
    stripe = 0.5 + 0.5 * np.sin((xx * 0.9 + yy * 1.7) * 0.6)
    img[..., 1] = img[..., 1] * 0.4 + stripe * 0.6
    for gy in range(30, h - 40, 90):
        for gx in range(20, w - 60, 70):
            img[gy:gy + 40, gx:gx + 55, 2] = 0.15 + 0.7 * stripe[gy:gy + 40, gx:gx + 55]
    rng = np.random.default_rng(7)
    img += rng.normal(0, 0.012, img.shape).astype(np.float32)
    return np.clip(img, 0, 1).astype(np.float32)


# ---------------------------------------------------------------- 自检
def selftest(verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    ok = True
    src = make_test_image(800, 450)
    plan = make_plan(800, 450, scale=4.0, preset="auto", tolerance=0.20,
                     overlap=64, super_pct=0.20, multiple_of=16,
                     max_render_mp=64.0, max_render_edge=16384)  # 关掉预算看纯几何
    log(f"[plan] {plan}  tiles={plan.n_tiles}  R={plan.R_short}x{plan.R_long} "
        f"({plan.render_mp:.2f} MP/tile)")
    log(f"[plan] 块短边(画布)={min(plan.tile_w, plan.tile_h)}  "
        f"块短边(原图)={min(plan.tile_w, plan.tile_h)/plan.scale:.1f}  "
        f"瓦片长宽比={plan.tile_w/plan.tile_h:.3f}")

    # ---- 参照：整图一次性 4x（理想画布）
    ideal = pil_resize(src, (plan.out_w, plan.out_h), "lanczos")

    # ========== 测试 A：几何精确性 ==========
    tiles = split(ideal, plan)
    merged = merge(tiles, plan)
    err_a = float(np.abs(merged - ideal).max())
    log(f"[A 几何] 切块+合成 vs 理想画布: max|err| = {err_a:.3e}   "
        f"PSNR={psnr(merged, ideal):.1f} dB")
    ok &= err_a < 1e-5

    # ========== 测试 B：真的走「原图切块 -> 模型 -> 合成」链路 ==========
    tiles_b, weights = [], tile_weights(plan)
    for (x, y, w, h), (sx, sy, sw, sh) in zip(plan.canvas_rects, plan.src_rects):
        crop = src[sy:sy + sh, sx:sx + sw]
        up = pil_resize(crop, (plan.R_long, plan.R_short), "lanczos")   # 假模型
        back = pil_resize(up, (w, h), "lanczos")                        # 缩回块尺寸
        tiles_b.append(back)
    merged_b = merge(tiles_b, plan, weights)
    log(f"[B 链路] 4x 分块放大后合成 vs 整图一次性放大: "
        f"PSNR={psnr(merged_b, ideal):.2f} dB")

    def seam_score(img):
        """块边界一圈的梯度 / 图内平均梯度。接近 1 说明接缝与图内纹理无异。"""
        gx = np.abs(np.diff(img.mean(2), axis=1))
        gy = np.abs(np.diff(img.mean(2), axis=0))
        seam = [gx[min(gx.shape[0] - 1, y), :].mean() for y in plan.ys[1:]]
        seam += [gy[:, min(gx.shape[1] - 1, x)].mean() for x in plan.xs[1:]]
        return float(np.mean(seam)), float(gx.mean() + gy.mean()) / 2

    sB, gB = seam_score(merged_b)
    sI, gI = seam_score(ideal)
    log(f"[B 接缝] 边界梯度 {sB:.5f} vs 图内平均 {gB:.5f} | 理想图 {sI:.5f} vs {gI:.5f} "
        f"-> 比值 {sB/max(gB,1e-9):.3f} / {sI/max(gI,1e-9):.3f}")
    ok &= (sB / max(gB, 1e-9)) < 1.6 * (sI / max(gI, 1e-9))

    # ========== 测试 C：模依输出不一致时，羽化 vs 直接平均 vs 硬拼 ==========
    rng = np.random.default_rng(3)
    gains = [1.0 + rng.uniform(-0.08, 0.08) for _ in range(plan.n_tiles)]
    tiles_c = [np.clip(t * g, 0, 1) for t, g in zip(split(ideal, plan), gains)]
    ones_w = [np.ones(t.shape[:2], np.float32) for t in tiles_c]
    merged_feather = merge(tiles_c, plan, tile_weights(plan))
    merged_avg = merge(tiles_c, plan, ones_w)
    hard = np.zeros_like(ideal)
    for t, (x, y, w, h) in zip(tiles_c, plan.canvas_rects):
        hard[y:y + h, x:x + w] = t

    def step_score(img):
        E = (img.astype(np.float64) - ideal.astype(np.float64)).mean(2)
        vals = [np.abs(np.diff(E[:, x - 1:x + 2], axis=1)).mean() for x in plan.xs[1:]]
        vals += [np.abs(np.diff(E[y - 1:y + 2, :], axis=0)).mean() for y in plan.ys[1:]]
        return float(np.mean(vals)) if vals else 0.0

    sc_f, sc_a, sc_h = step_score(merged_feather), step_score(merged_avg), step_score(hard)
    log(f"[C 容错] 接缝台阶(越小越好): 羽化={sc_f:.5f}  直接平均={sc_a:.5f}  硬拼={sc_h:.5f}")
    ok &= sc_f < 0.25 * sc_h
    ok &= sc_f <= sc_a

    # ========== 测试 D：权重归一 / 边缘不压暗 ==========
    ones = [np.ones(t.shape, np.float32) for t in tiles]
    m_ones = merge(ones, plan)
    err_d = float(np.abs(m_ones - 1.0).max())
    log(f"[D 归一] 全 1 块合成结果偏离 1 的最大值 = {err_d:.3e}")
    ok &= err_d < 1e-5

    cov = np.zeros((plan.out_h, plan.out_w), np.float32)
    for (x, y, w, h) in plan.canvas_rects:
        cov[y:y + h, x:x + w] += 1
    log(f"[覆盖] 最少覆盖次数={int(cov.min())} 最多={int(cov.max())} "
        f"(块尺寸恒定={len({t.shape for t in tiles})==1})")
    ok &= cov.min() >= 1

    # ---- 出图
    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(outdir, exist_ok=True)
    H, W = plan.out_h, plan.out_w
    vw = 900; vh = int(round(900 * H / W))
    panels = [pil_resize(ideal, (vw, vh)), pil_resize(merged_b, (vw, vh))]
    panels.append(pil_resize(np.clip(np.abs(merged_b - ideal) * 40.0, 0, 1), (vw, vh)))
    grid = ideal.copy()
    for (x, y, w, h) in plan.canvas_rects:
        grid[max(0, y - 2):y + 2, max(0, x - 2):x + w + 2] = [1, 0, 0]
        grid[max(0, y - 2):y + h + 2, max(0, x - 2):x + 2] = [1, 0, 0]
    panels.append(pil_resize(grid, (vw, vh)))
    sheet = np.concatenate([np.pad(p, ((4, 4), (4, 4), (0, 0))) for p in panels], axis=1)
    Image.fromarray((np.clip(sheet, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(outdir, "selftest.png"))
    Image.fromarray((np.clip(merged_b, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(outdir, "merged_4x.png"))
    if plan.cols > 1:
        cx = plan.xs[1]
        bw = 420 if plan.out_w >= 840 else plan.out_w // 2
        y0 = max(0, plan.out_h // 2 - 210)
        c1 = ideal[y0:y0 + 420, max(0, cx - bw // 2): cx + bw // 2]
        c2 = merged_b[y0:y0 + 420, max(0, cx - bw // 2): cx + bw // 2]
        cs = np.concatenate([np.pad(c1, ((2, 2), (2, 2), (0, 0))),
                             np.pad(c2, ((2, 2), (2, 2), (0, 0)))], axis=1)
        Image.fromarray((np.clip(cs, 0, 1) * 255).astype(np.uint8)).save(
            os.path.join(outdir, "seam_100pct.png"))
    log(f"[出图] {outdir}\\selftest.png / merged_4x.png / seam_100pct.png")
    log("SELFTEST " + ("PASS" if ok else "FAIL"))
    return ok


# ---------------------------------------------------------------- 计划表
def report():
    cases = [(1024, 1024), (1152, 1080), (1400, 1080), (1536, 1024),
             (1920, 1080), (3240, 1080), (3456, 1080), (2560, 1440),
             (3840, 2160), (4096, 4096), (6000, 1000), (1080, 1920)]
    hdr = (f"{'输入':>11} {'x':>3} {'长/短':>5} {'旧规则':>7} {'新规则':>7} "
           f"{'网格':>7} {'块(画布)':>13} {'块(原图)':>11} {'瓦片比':>6} "
           f"{'R(渲染)':>13} {'MP/块':>6} {'块数':>4}")
    print("\n== 出图计划表 (overlap=64, super=20%, multiple_of=16, "
          "预算 4MP / 2560px 上限) ==")
    print(hdr)
    print("-" * 78)
    for (w, h) in cases:
        for sc in (2.0, 4.0):
            p_old = make_plan(w, h, sc, "auto", 0.20, 64, 0.20, 16, 4.0, 2560,
                              legacy_rule=True)
            p_new = make_plan(w, h, sc, "auto", 0.20, 64, 0.20, 16, 4.0, 2560,
                              legacy_rule=False)
            r = max(p_new.out_w, p_new.out_h) / min(p_new.out_w, p_new.out_h)
            diff = " *" if p_old.pattern != p_new.pattern else ""
            print(f"{w}x{h:<5} {sc:>3.0f} {r:>5.2f} {p_old.pattern:>7} "
                  f"{p_new.pattern:>7} {p_new.cols}x{p_new.rows:<5} "
                  f"{p_new.tile_w}x{p_new.tile_h:<9} "
                  f"{p_new.tile_w/sc:.0f}x{p_new.tile_h/sc:<7.0f} "
                  f"{p_new.tile_w/p_new.tile_h:>6.2f} "
                  f"{p_new.R_short}x{p_new.R_long:<7} {p_new.render_mp:>6.2f} "
                  f"{p_new.n_tiles:>4}{diff}")
    print("\n== 阈值对比 (tol=20%) ==")
    print(f"  旧规则: 4x1 当 r>={4*(1-0.2):.2f}, 3x3 当 r<={1.5*(1-0.2):.2f}")
    print(f"  天然分界(瓦片长宽比相等): sqrt(6)={SQ6:.3f}, sqrt(1.5)={SQ15:.3f}")
    for tol in (0.0, 0.10, 0.20, 0.30):
        segs = implied_thresholds(tol)
        txt = "  ".join(f"r={a:.2f}:{p1}->{p2}" for a, p1, p2 in segs)
        print(f"  新规则 tol={tol*100:>3.0f}%: {txt}")
    print("\n  各形态在 r 上的瓦片长宽比:")
    for L, S in AUTO_CANDIDATES:
        vals = [f"r={r:.2f}->{tile_aspect(r, L, S):.2f}"
                for r in (1.0, 1.5, 2.0, 2.5, 3.0, 4.0)]
        print(f"    {L}x{S}: " + "  ".join(vals))


# ---------------------------------------------------------------- 真实照片验证
def photo_demo(path, scale=4.0, short_side=506, overlap=64, super_pct=0.20):
    """用真实照片走一遍完整链路，出对比图（左：整图一次性放大 右：分块+合成）。"""
    im = Image.open(path)
    im.draft("RGB", (4000, 4000))
    im = im.convert("RGB")
    w, h = im.size
    # 居中裁成 16:9 再缩到目标短边
    tar = 16 / 9
    if w / h > tar:
        nw = int(h * tar); im = im.crop(((w - nw) // 2, 0, (w + nw) // 2, h))
    else:
        nh = int(w / tar); im = im.crop((0, (h - nh) // 2, w, (h + nh) // 2))
    im = im.resize((int(short_side * tar), short_side), Image.LANCZOS)
    src = np.asarray(im, np.float32) / 255.0
    src = src.astype(np.float32)

    plan = make_plan(src.shape[1], src.shape[0], scale=scale, preset="auto",
                     tolerance=0.20, overlap=overlap, super_pct=super_pct,
                     multiple_of=16, max_render_mp=64.0, max_render_edge=16384)
    print(f"[photo] 输入 {src.shape[1]}x{src.shape[0]} -> 输出 {plan.out_w}x{plan.out_h} "
          f"网格 {plan.cols}x{plan.rows} 块 {plan.tile_w}x{plan.tile_h} "
          f"R={plan.R_short}x{plan.R_long} ({plan.n_tiles} 块)")

    ideal = pil_resize(src, (plan.out_w, plan.out_h), "lanczos")
    tiles = []
    for (x, y, w, h), (sx, sy, sw, sh) in zip(plan.canvas_rects, plan.src_rects):
        up = pil_resize(src[sy:sy + sh, sx:sx + sw], (plan.R_long, plan.R_short))
        tiles.append(pil_resize(up, (w, h)))
    merged = merge(tiles, plan, tile_weights(plan))
    print(f"[photo] 分块合成 vs 整图放大: PSNR={psnr(merged, ideal):.2f} dB")

    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(outdir, exist_ok=True)
    # 面板1/2：整图对照（缩到 900 宽）；面板3：接缝处 100% 裁剪对照
    vw = 900; vh = int(round(vw * plan.out_h / plan.out_w))
    a = pil_resize(ideal, (vw, vh)); b = pil_resize(merged, (vw, vh))
    d = pil_resize(np.clip(np.abs(merged - ideal) * 12.0, 0, 1), (vw, vh))
    cx = plan.xs[1] if plan.cols > 1 else plan.out_w // 2
    cy = plan.ys[1] if plan.rows > 1 else plan.out_h // 2
    cw, chh = 460, 460
    y0 = max(0, min(cy - chh // 2, plan.out_h - chh))
    x0a = max(0, cx - cw // 2)
    ca = ideal[y0:y0 + chh, x0a:x0a + cw].copy()
    cb = merged[y0:y0 + chh, x0a:x0a + cw].copy()
    mark = cx - x0a
    for arr in (ca, cb):
        arr[:, max(0, mark - 1):mark + 1] = [1, 0, 0]     # 红线 = 块边界
    crop_pair = np.concatenate([np.pad(ca, ((2, 2), (2, 2), (0, 0))),
                               np.pad(cb, ((2, 2), (2, 2), (0, 0)))], axis=1)
    crop_pair = pil_resize(crop_pair, (vw, int(round(vw * crop_pair.shape[0] / crop_pair.shape[1]))))

    def row(panels):
        hmax = max(p.shape[0] for p in panels)
        out = []
        for p in panels:
            p = np.pad(p, ((0, hmax - p.shape[0]), (0, 0), (0, 0)))
            out.append(np.pad(p, ((3, 3), (3, 3), (0, 0))))
        return np.concatenate(out, axis=1)

    sheet = np.concatenate([row([a, b]), row([d, crop_pair])], axis=0)
    sheet = np.pad(sheet, ((4, 4), (4, 4), (0, 0)))
    Image.fromarray((np.clip(sheet, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(outdir, "proof_photo.png"))
    Image.fromarray((np.clip(merged, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join(outdir, "proof_merged.png"))
    print(f"[photo] 出图 {outdir}\\proof_photo.png")


if __name__ == "__main__":
    import sys
    args = sys.argv[1:]
    if args and args[0] == "--photo":
        photo_demo(args[1] if len(args) > 1 else
                   r"D:\ComfyUI-aki-v3\ComfyUI\input\_11A3471.jpg")
    else:
        report()
        print()
        selftest()
