# -*- coding: utf-8 -*-
"""ComfyUI_magnify 的节点定义（两节点：Magnify Tile / Magnify Merge）。"""

import os
import random
import tempfile

import torch
from PIL import Image

try:                      # 被 ComfyUI 当包加载时走相对导入
    from . import magnify_core as core
except ImportError:       # 直接跑脚本 / 单文件调试时走绝对导入
    import magnify_core as core

PLAN_TYPE = "MAGNIFY_PLAN"

_BATCH_HINT = ("提示：tiles 是 N 张 batch，把超分节点的 batch_size / image_batch 设为 1，"
               "否则会把它当成视频帧做时序注意力（SeedVR2 的 temporal_overlap 也要 0）。")


def _first_image(image):
    """取 batch 第一张，返回 (n, h, w, c) 与告警列表。"""
    warn = []
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if image.shape[0] > 1:
        warn.append("输入是 %d 张 batch，本节点只处理第一张" % image.shape[0])
        image = image[:1]
    return image, warn


def _save_preview(img):
    """把 [H,W,C] float 预览图存进 ComfyUI 的 temp 目录，返回 ui 用的文件描述。

    **必须**返回可 JSON 序列化的 dict——把张量直接塞进 ui 会让 /history 序列化失败
    （TypeError: Object of type Tensor is not JSON serializable），前端随即报错断连。
    """
    if img.dim() == 4:
        img = img[0]
    h, w = int(img.shape[0]), int(img.shape[1])
    arr = (img.clamp(0.0, 1.0).numpy() * 255.0 + 0.5).astype("uint8")
    fn = "magnify_preview_%08d.png" % random.randint(0, 99999999)
    try:
        import folder_paths
        tmp = folder_paths.get_temp_directory()
    except Exception:
        tmp = tempfile.gettempdir()
    os.makedirs(tmp, exist_ok=True)
    Image.fromarray(arr).save(os.path.join(tmp, fn))
    print("[Magnify] preview %dx%d -> %s" % (w, h, os.path.join(tmp, fn)))
    return {"filename": fn, "subfolder": "", "type": "temp"}


class MagnifyTile:
    """自适应分块 + 超采分辨率：图片 -> 分块 batch + 计划 + R。"""

    CATEGORY = "Magnify"
    DESCRIPTION = ("按长宽比自适应选择分块形态，按显存预算自动加密，输出可直接 stack 的"
                   "分块 batch、渲染计划与超采短边尺寸 R。")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "tiling": ("BOOLEAN", {"default": True,
                                       "label_on": "true", "label_off": "false"}),
                "scale": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 8.0,
                                    "step": 0.05, "display": "number"}),
                "grid_preset": (core.PRESET_NAMES, {"default": "auto"}),
                "tolerance": ("FLOAT", {"default": 0.10, "min": 0.0, "max": 0.5,
                                        "step": 0.01, "display": "number"}),
                "overlap": ("INT", {"default": 64, "min": 0, "max": 512, "step": 8}),
                "supersample": ("FLOAT", {"default": 0.20, "min": 0.0, "max": 1.0,
                                          "step": 0.01, "display": "number"}),
                "multiple_of": ([8, 16, 32, 64], {"default": 16}),
                "max_tile_mp": ("FLOAT", {"default": 4.0, "min": 0.25, "max": 64.0,
                                          "step": 0.25, "display": "number"}),
                "max_tile_edge": ("INT", {"default": 2560, "min": 512, "max": 16384,
                                          "step": 64}),
                "max_tiles": ("INT", {"default": 9, "min": 1, "max": 64, "step": 1}),
                "min_tile_src": ("INT", {"default": 192, "min": 32, "max": 2048,
                                         "step": 32}),
                "model_mode": (["size", "scale"], {"default": "size"}),
                "model_scale": ("INT", {"default": 4, "min": 1, "max": 16}),
                "resize_method": (core.RESIZE_METHODS, {"default": "bicubic"}),
                "preview": ("BOOLEAN", {"default": True,
                                        "label_on": "true", "label_off": "false"}),
            }
        }

    RETURN_TYPES = ("IMAGE", PLAN_TYPE, "INT", "INT", "INT", "INT", "INT",
                    "INT", "INT", "INT", "INT", "INT", "STRING")
    RETURN_NAMES = ("image", "plan", "resolution", "resolution_long",
                    "tile_width", "tile_height",
                    "input_tile_w", "input_tile_h", "grid_x", "grid_y",
                    "out_width", "out_height", "info")
    FUNCTION = "run"
    OUTPUT_NODE = False

    def run(self, image, tiling, scale, grid_preset, tolerance, overlap, supersample,
            multiple_of, max_tile_mp, max_tile_edge, max_tiles, min_tile_src,
            model_mode, model_scale, resize_method, preview=True):
        image, warn = _first_image(image)
        plan = core.plan_tiles(
            src_w=image.shape[2], src_h=image.shape[1], scale=scale,
            preset=grid_preset, tolerance=tolerance, overlap=overlap,
            supersample=supersample, multiple_of=int(multiple_of),
            max_tile_mp=max_tile_mp, max_tile_edge=max_tile_edge,
            max_tiles=int(max_tiles), min_tile_src=min_tile_src,
            model_mode=model_mode,
            model_scale=model_scale, resize_method=resize_method,
            tiling=bool(tiling),
        )
        plan["warnings"] = warn + plan["warnings"]

        tiles = core.split_tiles(image, plan)
        batch = torch.stack(tiles, 0) if tiles else image[:0]

        info = core.plan_info(plan)
        if model_mode == "size" and plan["n_tiles"] > 1:
            info += "\n\n" + _BATCH_HINT

        ui = {"text": [info]}
        if preview:
            ui["images"] = [_save_preview(core.render_preview(image, plan))]
        else:
            info += "\n\npreview = false"
            ui["text"] = [info]

        return {
            "ui": ui,
            "result": (batch, plan, plan["resolution"], plan["R_long"],
                       plan["tile_w"], plan["tile_h"],
                       plan["input_w"], plan["input_h"], plan["cols"], plan["rows"],
                       plan["out_w"], plan["out_h"], info),
        }


class MagnifyMerge:
    """把（超分后的）分块按计划羽化合成回整图。"""

    CATEGORY = "Magnify"
    DESCRIPTION = ("接收 Magnify Tile 的 plan 与任意尺寸的模型输出分块，先对齐到画布矩形，"
                   "再用归一化羽化权重加权合成，接缝不可见、边缘不压暗。")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "plan": (PLAN_TYPE,),
            },
            "optional": {
                "blend": (["feather", "average", "hard"], {"default": "feather"}),
                "feather_power": ("FLOAT", {"default": 1.0, "min": 0.2, "max": 4.0,
                                            "step": 0.1, "display": "number"}),
                "color_match": (["off", "overlap_mean"], {"default": "off"}),
                "auto_crop": ("BOOLEAN", {"default": True}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "run"
    OUTPUT_NODE = False

    def run(self, image, plan, blend="feather", feather_power=1.0,
            color_match="off", auto_crop=True):
        tiles = image
        if tiles.dim() == 3:
            tiles = tiles.unsqueeze(0)
        # 分块开关关闭时，plan 里带 passthrough 标记：不裁不拼，原样往下传
        if isinstance(plan, dict) and plan.get("passthrough"):
            out = tiles.float()
            info = ("merge: tiling = false  ->  passthrough  %d × %d  (%d frame(s), not merged)"
                    % (out.shape[2], out.shape[1], out.shape[0]))
            if plan.get("warnings"):
                info += "\n" + "\n".join("⚠ " + w for w in plan["warnings"])
            return {"ui": {"text": [info]}, "result": (out, info)}

        # 模型可能把 batch 拆开又拼回来，按块序号对齐
        rects = plan["canvas_rects"]
        if tiles.shape[0] < len(rects):
            raise ValueError(
                "分块数量不匹配：收到 %d 块，计划需要 %d 块。"
                "若超分节点会改变 batch 大小，请让它逐块处理并保持张量顺序。"
                % (tiles.shape[0], len(rects)))
        parts = [tiles[i] for i in range(len(rects))]

        merged = core.merge_tiles(parts, plan, blend=blend,
                                  feather_power=feather_power,
                                  color_match=color_match, auto_crop=auto_crop)
        out = merged.unsqueeze(0)

        info = ("合成完成  %d × %d  (%d 块, blend=%s, color_match=%s)"
                % (out.shape[2], out.shape[1], len(parts), blend, color_match))
        if plan.get("warnings"):
            info += "\n" + "\n".join("⚠ " + w for w in plan["warnings"])
        return {"ui": {"text": [info]}, "result": (out, info)}


NODE_CLASS_MAPPINGS = {
    "MagnifyTile": MagnifyTile,
    "MagnifyMerge": MagnifyMerge,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MagnifyTile": "Magnify 分块 · Tile (自适应)",
    "MagnifyMerge": "Magnify 合成 · Merge (羽化)",
}
