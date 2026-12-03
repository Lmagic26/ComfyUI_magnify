# -*- coding: utf-8 -*-
"""Magnify TE Loop：把分块 batch 逐块喂给 TE-Speed 的 SeedVR2 集成节点。

为什么要这个节点：TE 的集成节点没有 batch_size，会把 N 张块当成同一个视频的 N 帧
做跨帧注意力，块与块内容不相干就会串味（实测会凭空长出瓶盖）。这里在**一个 prompt 内**
循环，每次只喂 1 张，既避开跨帧注意力，又省掉"每块一个 prompt"反复搬运权重的开销。

依赖 TE-Speed 插件；没装时会在运行时报一句人话，不影响本包另外两个节点加载。
"""

import time

import torch

try:                      # 被 ComfyUI 当包加载时走相对导入
    from .nodes import PLAN_TYPE
except ImportError:       # 直接跑脚本时
    from nodes import PLAN_TYPE

_TE_KEY = "TESpeedSeedVR2Integrated"


def _te_class():
    """从 ComfyUI 的节点注册表里拿 TE 的集成节点类。"""
    try:
        import nodes as comfy_nodes
    except Exception:
        return None
    return comfy_nodes.NODE_CLASS_MAPPINGS.get(_TE_KEY)


def _unwrap(res):
    """兼容 (images,) / {"result": (images,)} 两种返回形状。"""
    if isinstance(res, dict):
        res = res.get("result", res)
    if isinstance(res, (tuple, list)):
        res = res[0]
    return res


class MagnifyTeLoop:
    """逐块调用 TE-Speed SeedVR2，输出可直接交给 Magnify Merge 的 batch。"""

    CATEGORY = "Magnify"
    DESCRIPTION = ("把分块 batch 逐张喂给 TE-Speed 的 SeedVR2 集成节点（每次 batch=1），"
                   "避开它的跨帧注意力串味；长边默认取 plan 的 resolution_long。")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "model": ("MODEL",),
                "vae": ("VAE",),
                "steps": ("INT", {"default": 1, "min": 1, "max": 50}),
                "mode": (["speed", "balanced", "quality"], {"default": "speed"}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFF}),
                "max_long_edge": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 2,
                                          "tooltip": "目标长边；0 = 用 plan 的 resolution_long"}),
                "color_correction_method": (["lab", "wavelet", "adain", "none"],
                                            {"default": "lab"}),
                "attention_backend": (["sage", "comfy_auto"], {"default": "sage"}),
            },
            "optional": {
                "plan": (PLAN_TYPE, {"tooltip": "接 Magnify Tile 的 plan，用来取长边与块数"}),
                "vae_tiling": (["auto", "enabled", "disabled"], {"default": "auto"}),
                "vae_tile_size": ("INT", {"default": 512, "min": 256, "max": 4096, "step": 64}),
                "vae_tile_overlap": ("INT", {"default": 64, "min": 0, "max": 512, "step": 16}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "run"

    def run(self, image, model, vae, steps, mode, seed, max_long_edge,
            color_correction_method, attention_backend,
            plan=None, vae_tiling="auto", vae_tile_size=512, vae_tile_overlap=64):
        cls = _te_class()
        if cls is None:
            raise RuntimeError(
                "找不到 TESpeedSeedVR2Integrated：请确认已安装 TE-Speed-VOSR2 插件并重启 ComfyUI，"
                "或者改用原生 SeedVR2VideoUpscaler（batch_size=1）配合本包的分块。")

        if image.dim() == 3:
            image = image.unsqueeze(0)
        n = int(image.shape[0])

        if not max_long_edge:
            if not isinstance(plan, dict) or "R_long" not in plan:
                raise RuntimeError("max_long_edge=0 时必须把 plan 接进来（或用 plan 的 resolution_long）。")
            max_long_edge = int(plan["R_long"])

        node = cls()
        fn = getattr(node, cls.FUNCTION)

        declared = {}
        try:
            spec = cls.INPUT_TYPES()
            for sec in ("required", "optional"):
                for k in (spec.get(sec) or {}):
                    declared[k] = True
        except Exception:
            pass

        # 只传目标节点确实声明了的输入，避免它的版本差异把自己写死
        extra = {}
        for k, v in (("vae_tiling", vae_tiling), ("vae_tile_size", vae_tile_size),
                     ("vae_tile_overlap", vae_tile_overlap),
                     ("video_batch_size", 1), ("temporal_overlap", 0)):
            if k in declared:
                extra[k] = v

        try:
            import comfy.utils as cu
            bar = cu.ProgressBar(n)
        except Exception:
            bar = None

        outs = []
        t_all = time.time()
        for i in range(n):
            t0 = time.time()
            res = fn(model=model, vae=vae, images=image[i:i + 1],
                     max_long_edge=int(max_long_edge), seed=int(seed), steps=int(steps),
                     processing_control_value=0.0, mode=mode,
                     color_correction_method=color_correction_method,
                     attention_backend=attention_backend, **extra)
            out = _unwrap(res)
            if out.dim() == 3:
                out = out.unsqueeze(0)
            outs.append(out[0:1].float())
            print("[Magnify TE Loop] %d/%d  %.1f s" % (i + 1, n, time.time() - t0))
            if bar is not None:
                bar.update(1)

        out = torch.cat(outs, dim=0)
        total = time.time() - t_all
        info = ("TE loop %.1f s  (%d 块, 每块 %.1f s, 长边 %d, %d×%d)"
                % (total, n, total / max(1, n), int(max_long_edge),
                   out.shape[2], out.shape[1]))
        return {"ui": {"text": [info]}, "result": (out, info)}


NODE_CLASS_MAPPINGS = {
    "MagnifyTeLoop": MagnifyTeLoop,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MagnifyTeLoop": "Magnify 超分 · TE Loop (逐块)",
}
