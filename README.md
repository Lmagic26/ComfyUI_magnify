# ComfyUI_magnify

Adaptive tiling and super-resolution-aware preprocessing for size-driven upscalers.

自适应分块与超采分辨率的前后处理套件。为 SeedVR2、VOSR2、ESRGAN 一类超分模型提供尺寸匹配、上下文充足、无冗余重采样的图像块，并将模型输出无缝拼回整图。

包含三个节点：

- **Magnify Tile**（分块）——按长宽比选择分块形态，按显存预算增加密度，切块，并给出超分模型应使用的短边目标尺寸 `R`。
- **Magnify Merge**（合成）——将模型输出的块对齐回画布矩形，按归一化羽化权重拼接成整图。
- **Magnify TE Loop**（可选）——将分块 batch 逐张送入 TE-Speed 的 SeedVR2 集成节点。该节点不提供 `batch_size`，多块同时送入会产生串扰。

中间接入任意超分模型节点，本套件不绑定具体模型。

## 设计动机

常见流程为「先放大 4 倍 → 切块 → 缩回 0.25 → 超分 → 拼回 4 倍画布」。其中「放大再缩回」带来两项额外代价：

1. 增加两次重采样（先 lanczos 放大，再 lanczos 缩小），细节被额外衰减一次；
2. 占用一份 4 倍画布内存（1080p 约 400 MB，4K 约 1.6 GB，属系统内存）。

对于 SeedVR2 这类**尺寸驱动**模型，这两步并不必要：其输入是「短边目标尺寸」，而非「输入 × 固定倍率」。本套件直接在原图上按坐标切块，不做任何重采样，并令 `R` 随块变化，保证每一块都由模型真实超分，而不是部分超分后再靠插值补足。

原有流程的实际问题并非固定的 `0.25`，而是 `R` 使用了常数公式 `2160 / 长宽比`：图像尺寸增大后，每块只有约 1432 宽的模型输入，却需要填充 2688 乃至 5384 宽的输出块，模型仅贡献其中一部分像素，其余由 lanczos 插值承担。

## 安装

将整个 `ComfyUI_magnify` 目录复制到：

```
ComfyUI/custom_nodes/ComfyUI_magnify
```

重启 ComfyUI 后，节点出现在右键菜单的 `Magnify` 分类下：

- `Magnify 分块 · Tile (自适应)`
- `Magnify 合成 · Merge (羽化)`
- `Magnify 超分 · TE Loop (逐块)`（需已安装 TE-Speed-VOSR2；未安装时其余两个节点可正常使用）

依赖仅为 ComfyUI 自带环境（torch、numpy、Pillow），无需额外安装。

## 接线

```
LoadImage ──► Magnify Tile ──image──────► [超分模型] ──► Magnify Merge ──► SaveImage
                    │                        ▲   ▲                 ▲
                    ├──resolution────────────┘   │                 │
                    └──plan───────────────────────────────────────┘
```

`examples/magnify_seedvr2.json` 为按此结构连接好的工作流（LoadImage → Tile → SeedVR2 → Merge → SaveImage，含 SeedVR2 的 DiT/VAE 加载器与参数），可直接导入 ComfyUI 使用。该文件由 `tools/make_example.py` 依据运行中 ComfyUI 的 `/object_info` 槽位顺序生成并完成结构校验；节点尚未装入 `custom_nodes` 时同样可生成（Magnify 的槽位从本包的 `INPUT_TYPES` 读取）。

三点注意事项：

1. `resolution`（短边）与 `resolution_long`（长边）应接入超分节点的尺寸输入。SeedVR2 使用短边目标值，对应参数名为 `resolution`。
2. `plan` 由 Tile 直接连接至 Merge。它是一个纯 Python 字典，仅在单次执行内有效，保存工作流时不保留内容。
3. **超分节点的 batch 必须设为 1**（SeedVR2：`batch_size=1`、`temporal_overlap=0`；VOSR2：`image_batch=1`）。`image` 是包含 N 张图像的 batch，而 SeedVR2/VOSR2 会将 batch 视为视频帧执行时序注意力，导致跨块串扰。Merge 按顺序取块，batch 顺序不可打乱。

## 参数：Magnify Tile

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `image` | — | 输入图像。多张 batch 时仅处理第一张，并给出提示。 |
| `tiling` | true | 分块开关。`true` 为自适应分块；`false` 为整图直通，仅输出一张原图，不裁切也不拼接，Merge 接收到该标记后原样输出。用于对比分块与不分块的效果，或处理小图。 |
| `scale` | 2.0 | 输出相对输入的倍率，范围 1.0–8.0。最终画布为原图 × `scale`。 |
| `grid_preset` | auto | `auto` 按长宽比自动选择；也可强制指定 `1x4 / 2x3 / 3x3 / 3x2 / 4x1`，含义为**列 × 行**（按当前图像方向）：`4x1` 表示 4 列 1 行，`1x4` 表示 1 列 4 行。 |
| `tolerance` | 0.10 | 自动选择形态时的容差。候选块形状与理想值的偏差在该范围内时，选择块数更少的方案。设为 0 时严格贴合理想形状，但可能增加块数。 |
| `overlap` | 64 | 重叠像素数，按画布像素计。换算回原图时为 `overlap / scale`。 |
| `supersample` | 0.20 | 超采比例。`R = 块短边 × (1 + supersample)`，再向上对齐至 `multiple_of`。 |
| `multiple_of` | 16 | `R` 的对齐粒度。SeedVR2 内部使用 `DivisiblePad(16)`，建议取 16；其他模型对齐至 8 通常足够。 |
| `max_tile_mp` | 4.0 | 每块渲染长边接近 `R` 时的目标像素上限（百万像素）。超出时按整数倍增加块数，降低单块尺寸。6 GB 显存建议 1.5–2.5。 |
| `max_tile_edge` | 2560 | 每块渲染长边的硬性上限，超出时同样增加块数。 |
| `max_tiles` | 9 | 块数硬上限。达到上限后停止加密，单块可能超出预算，此时给出警告。3×3=9 为拼接耗时与质量的经验上限。 |
| `min_tile_src` | 192 | 原图块小于该值后不再增加密度（继续加密无法获得更多细节，仅增加开销），并给出警告。 |
| `model_mode` | size | `size` 为尺寸驱动（SeedVR2，通过 `resolution` 输出）；`scale` 为倍率驱动（VOSR2、ESRGAN，块被缩放至模型输入尺寸）。 |
| `model_scale` | 4 | 仅 `model_mode=scale` 时使用：模型的固定倍率。块输入尺寸 = 画布块 × (1 + supersample) / model_scale。 |
| `resize_method` | bicubic | 仅在需要重采样时使用（`scale` 模式、合成对齐）。`size` 模式下切块为纯裁剪，不重采样。 |
| `preview` | true | 启用后在节点下方显示带块编号的缩略图（写入 ComfyUI 的 temp 目录）。关闭可省去一次缩略图绘制与写盘，批量处理时建议关闭。 |

输出：

| 输出 | 类型 | 用途 |
| --- | --- | --- |
| `image` | IMAGE | N 张尺寸相同的图像块，可直接送入模型。 |
| `plan` | MAGNIFY_PLAN | 传给 Merge 的坐标与权重计划。 |
| `resolution` | INT | **短边**目标尺寸 `R`（`size` 模式；`scale` 模式下为 0）。连接 SeedVR2 的 `resolution`。 |
| `resolution_long` | INT | **长边**目标尺寸（按当前块长宽比换算，已对齐至 2），供仅接受长边的超分节点使用。 |
| `tile_width` / `tile_height` | INT | 画布上的块尺寸（含重叠）。 |
| `input_tile_w` / `input_tile_h` | INT | 实际送入模型的块尺寸。 |
| `grid_x` / `grid_y` | INT | 列数与行数。 |
| `out_width` / `out_height` | INT | 最终画布尺寸。 |
| `info` | STRING | 可读的计划报告。 |

## 参数：Magnify Merge

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `image` | — | 模型输出的块，尺寸不限，无需等于画布块。 |
| `plan` | — | 来自 Magnify Tile。plan 含 `passthrough` 标记（上游 `tiling=false`）时，本节点不裁切也不拼接，将 `image` 原样输出，`info` 中记录 `merge: tiling = false -> passthrough`。 |
| `blend` | feather | `feather` 为余弦羽化（推荐）；`average` 为直接平均（可能产生接缝）；`hard` 为后块覆盖前块（用于排错）。 |
| `feather_power` | 1.0 | 大于 1 时羽化更陡（过渡更快），小于 1 时更平缓。 |
| `color_match` | off | `overlap_mean` 使用已拼区域的重叠部分做均值对齐，块间亮度漂移较大时启用。 |
| `auto_crop` | true | 模型输出长宽比与目标相差超过 2% 时（例如 SeedVR2 补齐 16 的倍数产生黑边），先按目标比例居中裁切再缩放。 |

## 参数：Magnify TE Loop

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `image` | — | 分块 batch，连接 `Magnify Tile.image`。 |
| `model` / `vae` | — | 连接 `TESpeedSeedVR2Loader` 的两个输出。 |
| `plan` | — | 连接 `Magnify Tile.plan`，用于读取长边与块数。 |
| `steps` | 1 | TE 的采样步数。 |
| `mode` | speed | `speed` / `balanced` / `quality`。 |
| `seed` | 42 | 随机种子。 |
| `max_long_edge` | 0 | 0 表示自动使用 plan 的 `resolution_long`；填入正值则覆盖。 |
| `color_correction_method` | lab | `lab` / `wavelet` / `adain` / `none`。 |
| `attention_backend` | sage | `sage` / `comfy_auto`。 |
| `vae_tiling` | auto | `auto` / `enabled` / `disabled`。 |
| `vae_tile_size` | 512 | VAE 分块边长，范围 256–4096。 |
| `vae_tile_overlap` | 64 | VAE 分块重叠。 |

输出：`image`（N 张超分后的块 batch，连接 `Magnify Merge.image`）、`info`（文本）。

### 逐块处理的原因

TE-Speed 的 `TESpeedSeedVR2Integrated` 不提供 `batch_size`，会将传入的 batch 视为同一视频的 N 帧执行跨帧注意力。分块 batch 中的各块彼此无关，因而互相污染：实测第 2 块中出现镜像的瓶盖，拼接后形成重影。设置 `video_batch_size=1`、`temporal_overlap=0` 均无效（输出逐字节相同，更换 int8 与 fp8 权重后输出哈希亦相同）。逐块送入即可消除该问题；本节点在**单次 prompt 内**循环调用 TE，省去每块新建 prompt 的调度开销。

### 实测（RTX 3060 6 GB，1536×1024 @4× → 6144×4096 = 25.2 MP）

| 方案 | 块数 | 每块渲染 | 单块耗时 | 总计 | 质量 |
| --- | --- | --- | --- | --- | --- |
| 原生 SeedVR2 fp8 + 分块 | 6 | 6.26 MP | — | **220 s** | 干净 |
| TE 批量送入 6 块 | 6 | 6.26 MP | — | 16 s 级 | **重影** |
| TE 逐块（手工拼接 6 个 TE 节点 = 6 个 prompt） | 6 | 6.26 MP | 19.6 s | 124 s | 干净 |
| **TE Loop 节点（3×2 六块）** | 6 | 6.26 MP | 18.0 s | **112.6 s** | 干净 |
| **TE Loop 节点（4×1 四块）** | 4 | 9.38 MP | 25.2 s | **104.7 s** | 干净 |

耗时拟合：`T ≈ 7 s × 块数 + 2.7 s/MP × 总渲染像素`（六块 42+68=110，实测 108；四块 28+68=96，实测 101）。

作为对照，TE 整图一次处理实测为 `T ≈ 3.3 s + 2.76 s/MP`（8.28 MP 26.1 s、11.18 MP 34.1 s），外推至 25 MP 约 73 s，但该尺寸下会发生显存不足（12 MP 即超出）。因此 105–112 s 是 TE + SeedVR2 执行 4× 放大的实际速度。其中 7 s/块是 TE 每次调用内部重新载入 3.2 GB 权重的固定成本，节点内循环无法规避；进一步提速需由 TE 暴露 `batch_size` 或支持跨调用缓存。

## 超分模型的接法

**SeedVR2（尺寸驱动，推荐 `model_mode=size`）**

```
Magnify Tile.resolution ──► SeedVR2VideoUpscaler.resolution
                            batch_size = 1
                            temporal_overlap = 0
                            max_resolution = 0（不要设置上限，否则会把 R 压回）
```

`resolution` 为短边目标值，SeedVR2 按长宽比推导长边。其内部使用 `DivisiblePad(16)` 补齐黑边，`multiple_of=16` 与 Merge 的 `auto_crop` 共同处理该偏差。

**VOSR2（倍率驱动，`model_mode=scale`）**

```
Magnify Tile（model_mode=scale, model_scale=2）
image ──► TESpeedVOSR2Image(scale=2, image_batch=1)
```

VOSR2 的 `scale` 为整数倍率，不接受目标尺寸，因此超采通过缩小块输入实现：输入块 = 画布块 × 1.2 / 2。其内部另有 `tile_strategy`，由于块本身尺寸已较小，设置为 `full_frame` 交由外层控制分块。

**ESRGAN / 4x 模型（`model_mode=scale`, `model_scale=4`）**

同上，`model_scale` 填写模型的固定倍率。Merge 会将 4 倍输出缩回画布矩形，因此模型倍率与 `scale` 不必相等。

**TE-Speed VOSR2（`TESpeedVOSR2Image`，`model_mode=scale`）**：可正常使用，`scale` 填写模型倍率，`image_batch=1`。

**TE-Speed SeedVR2（`TESpeedSeedVR2Integrated`，`model_mode=size`）**：可运行，int8 权重亦可加载，但**仅接受单张输入**，分块需配合 `Magnify TE Loop`。

实测其 `max_long_edge` 为目标长边（输入长边 640、给定 1024 时输出 682×1024），因此接入时应将 `resolution_long` 连接到 `max_long_edge`，而非 `resolution`。

## 现成工作流

| 文件 | 接线 |
| --- | --- |
| `examples/magnify_seedvr2.json` | LoadImage → Tile → 原生 SeedVR2 → Merge |
| `examples/magnify_te_loop.json` | LoadImage → Tile → **TE Loop** → Merge（TE 的 int8 权重） |

两者均可直接导入 ComfyUI 运行。`magnify_te_loop.json` 已通过 `tools/ui_to_api.py` 转为 API 格式并实际运行：输入 768×768 @4× → 3072×3072，3×3 九块，每块 1.68 MP，耗时 71.5 s，输出无接缝。

重新生成方式：`python tools\make_example.py` 与 `python tools\make_example_loop.py`（需 ComfyUI 处于运行状态，端口通过 `MAGNIFY_HOST` 指定）。

## 自检

`python tests/test_core.py`（使用 ComfyUI 自带 Python，需要 torch）：

```
[1] 包加载（模拟 ComfyUI 的 spec_from_file_location，且不借助 sys.path）
[2] 几何：8 组尺寸，块尺寸恒定、无越界、覆盖 1~4 次
[3] 尺寸驱动链路：几何恒等误差 max|err| = 1.788e-07
    分块合成 vs 整图一次放大 PSNR = 64.73 dB
    块间 ±8% 亮度漂移下的接缝台阶：羽化 0.00038 / 平均 0.00636 / 硬拼 0.01278
[4] 倍率驱动链路：PSNR 52.98 dB
[5] 节点层：13 个输出齐全、ui 可 JSON 序列化、preview 开关生效、补边 13×5 可由 auto_crop 修正、块数不足时报错信息明确
[6] 出图自检（结果写入 proto/out/）   ALL PASS
```

## 已知限制

- 仅处理 RGB(A)。alpha 通道会被保留，但羽化权重同样作用于 alpha；如有需要可改为仅在 RGB 上羽化。
- `plan` 无法跨执行保存，重新运行必须先执行 Tile。
- 单块仍可能超出显存。调低 `max_tile_mp` 即可，节点会通过增加块数降低单块尺寸，而不是缩小图像。
- `max_tiles=9` 时，1920×1080 @4 只能切为 3×2，每块渲染至 R=2640（8.28 MP）。这并非必然超出显存：6 GB 显卡实测可运行 6.3 MP（1536×1024 2 倍），8.28 MP 仅大 31%，可行性较高，建议先实测一次。若确实不足，有三种选择：放宽 `max_tiles`（块数几乎不影响总时长，仅降低单块峰值）、降低 `scale`、分两步放大。
- 块数与拼接质量的关系（`tools/tilecount_probe.py`，同一张 1920×1080 @4，模拟每块亮度 ±8% 不一致）：

  | 块数上限 | 网格 | 每块原图 | R | 接缝台阶 |
  |---|---|---|---|---|
  | 9 | 3×2=6 | 651×548 | 2640 | 0.00016 |
  | 24 | 6×4=24 | 334×282 | 1360 | 0.00022 |
  | 60 | 9×6=54 | 228×194 | 944 | 0.00020 |

  接缝台阶几乎不随块数变化，归一化羽化不产生累积误差。总渲染像素同样与块数无关：`渲染总 MP ≈ 输出 MP × (1+超采)² × 重叠损耗`，6 块与 54 块计算结果相同。块数实际影响的是每块峰值显存（单块越大风险越高）与少量固定开销，而非总时长。
- 时间定标（RTX 3060 Laptop 6 GB 实测）：1536×1024 2 倍一次处理约 20 s，即 **3.2 s/MP**；据此 1920×1080 4 倍（渲染约 50 MP）约 2.5–3 分钟。更换显卡后可用 `tools/bench_history.py` 重新标定。
- 6 GB 显存参考配置：先使用 `max_tile_mp=4.0, max_tiles=9`（单块约 8 MP）实测；不足时退回 `max_tile_mp=2.0, max_tile_edge=1600, max_tiles=24`。

## 排错

**`RuntimeError: Error(s) in loading state_dict for NaDiT: ... ('Only Tensors of floating point and complex dtype can require gradients',)`**

DiT 加载器选中了 int8 / convrot 量化文件（`seedvr2_3b_int8_convrot.safetensors`）。该类文件的权重为 `int8/uint8` 张量，而 seedvr2_videoupscaler 2.5.24 未提供 convrot 反量化路径，张量经 `load_state_dict(..., assign=True)` 包装为 `requires_grad=True` 的 Parameter 时触发该错误（torch 仅允许浮点或复数张量带梯度）。此问题与本节点的分块、合成无关，发生在模型加载阶段。

改用 `seedvr2_ema_3b_fp8_e4m3fn.safetensors`（fp8，torch 2.9 下 `assign=True` 正常）。RTX 3060 6 GB 实测：427×640 @2 → 2×3=6 块，R=560，6 块全部完成耗时 26.5 s（含模型加载），输出 856×1280。

## 版本

- 0.2.0 — 三节点：Tile + Merge + TE Loop（逐块过 TE-Speed SeedVR2），新增 `tiling` 分块开关与 `preview` 开关。
- 0.1.0 — 两节点初版（自适应形态 + 预算加密 + 超采 R + 羽化合成）。

设计取舍与可行性分析见 `docs/设计评审与可行性.md`。

## 许可

MIT，见 `LICENSE`。
