# -*- coding: utf-8 -*-
"""ComfyUI_magnify —— 自适应分块 + 超采分辨率的超分前置/后置节点。

三个节点：
    Magnify Tile   图片 -> 分块 batch + 计划 + 超采短边 R
    Magnify Merge  分块 -> 整图（羽化合成，取代 TTP_Image_Assy）
    Magnify TE Loop 分块 batch -> 逐块过 TE-Speed SeedVR2 -> 超分 batch
                    （可选，只有装了 TE-Speed-VOSR2 才用得上）
"""

from .nodes import NODE_CLASS_MAPPINGS as _BASE_CLASSES
from .nodes import NODE_DISPLAY_NAME_MAPPINGS as _BASE_NAMES

NODE_CLASS_MAPPINGS = {}
NODE_CLASS_MAPPINGS.update(_BASE_CLASSES)
NODE_DISPLAY_NAME_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS.update(_BASE_NAMES)

# TE Loop 是可选节点：没装 TE-Speed-VOSR2 时它照样能被导入，
# 只是运行时点下去会报一句人话（找不到 TESpeedSeedVR2Integrated），
# 不会连累另外两个节点。
try:
    from .nodes_te_loop import NODE_CLASS_MAPPINGS as _LOOP_CLASSES
    from .nodes_te_loop import NODE_DISPLAY_NAME_MAPPINGS as _LOOP_NAMES
    NODE_CLASS_MAPPINGS.update(_LOOP_CLASSES)
    NODE_DISPLAY_NAME_MAPPINGS.update(_LOOP_NAMES)
except Exception as exc:  # pragma: no cover
    print("[Magnify] TE Loop 节点未启用：%s" % exc)

__version__ = "0.2.0"
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
