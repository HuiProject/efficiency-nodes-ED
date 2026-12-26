# 图像 LoRA 元数据与 Civitai 自动识别

生成图片时把「实际 seed、抽中的 LoRA 及强度、全部 LoRA 及强度、INFO 文本」写入 PNG 元数据，
并按 Civitai 上传解析器可识别的 A1111 `parameters` 格式自动写出提示词、Steps、CFG、Sampler、
Scheduler、Seed、模型与 LoRA 哈希（AutoV2），因此 **Civitai Gallery → Add Post 拖图即可自动识别**，
无需手动填写 LoRA。之后用新的 **`Load Image with LoRA Info 💬ED`**（或扩展后的 `Load Image 💬ED`）
即可直接打开图片读取并回显信息。

## 1. Save Image 🔔ED：保存路径分离

| 输入 | 默认 | 说明 |
|---|---|---|
| `filename_prefix` | `ComfyUI` | **文件名部分**（不含目录；支持 `%date:yyyy-MM-dd%` 等占位符）。旧版把目录写在 `filename_prefix` 里（例如 `%date:yyyy-MM-dd%/%date:MM-dd%`）的存档，在 `output_folder` 留空时会自动拆分为「目录 + 文件名」，保持旧路径；`output_folder` 已填时会丢弃 `filename_prefix` 中的目录部分。 |
| `used_seed` | `"-1"` | ED 元数据 seed 文本（`ed_seed`，`-1`/空 = 不写入；兼容数字与数字字符串）。建议连接 `LoRA Random Selector ED.SEED`（STRING）。A1111/Civitai `Seed:` 优先自动取工作流采样器 seed；无采样器时回退到本值。 |
| `output_folder` | 空 | **保存子文件夹**（位于 ComfyUI `output` 目录下；留空 = 根目录；支持 `%date:...%` 占位符与多级子目录，如 `MOSS/%date:yyyy-MM-dd%`）。 |

> 输入命名为 `used_seed` 而非 `seed`，避免 ComfyUI 自动追加 `control_after_generate`。
> 新增 `output_folder` 作为第三个 widget 追加在旧控件之后，旧存档的 `filename_prefix` / `used_seed` 不会被错位。

**输出**：`IMAGE` —— 把保存的图像 batch 原样透传给下游节点（可继续接 `Preview Image`、放大/后处理、或另一个保存节点）；同时仍作为输出节点保存文件并在前端显示缩略图。

## 2. Save Image 🔔ED：ED 元数据输入（可选，不接也可用）

| 输入 | 类型 | 写入 / 用途 | 推荐接线 |
|---|---|---|---|
| `used_seed` | `STRING` | `ed_seed`；Civitai `Seed:` 兜底（内部解析为整数） | `LoRA Random Selector ED.SEED` |
| `lora_pipe` | `ED_LORA_PIPE` | `ed_all_loras`（最终强度） + Civitai LoRA 列表/哈希（优先于 prompt 自动解析） | `Selector.LORA_PIPE` 或 `Normalizer.LORA_PIPE` |
| `selected_loras` | `STRING` (forceInput) | `ed_selected_loras` | `Selector.SELECTED` |
| `info` | `STRING` (forceInput) | `ed_lora_info` | `Selector.INFO` / `Normalizer.INFO` |
| `positive_prompt` | `STRING` (forceInput) | 覆盖 Civitai positive prompt | 动态 LLM/通配符提示词的最终文本（可选） |
| `negative_prompt` | `STRING` (forceInput) | 覆盖 Civitai negative prompt | 可选 |
| `model_name` | `STRING` (forceInput) | 覆盖模型文件名（`Model` / `Model hash` / 资源匹配） | 可选 |

不接 `lora_pipe` 时，LoRA 列表自动取自**实际通向保存图的 Power Lora Loader 链**（不会合并工作流中无关/已禁用分支里的其它 Loader），
强度为 prompt 中的源强度；接 `lora_pipe` 时使用运行时最终强度（含归一化/随机结果）。

## 3. Civitai 自动识别（A1111 `parameters`）

保存时自动从执行 prompt 图提取：

- **提示词**：positive / negative（沿 `Context Big` / `KSampler` / `CLIPTextEncode` / 开关 / 拼接节点解析；`ConditioningZeroOut` 视为空 negative）。
  动态生成节点（LLM、通配符运行时输出）无法从图还原时，用 `positive_prompt` / `negative_prompt` 覆盖。
- **采样参数**：`Steps`、`CFG scale`、采样器（按 Civitai/A1111 显示名映射，Karras/Exponential 后缀）、`Schedule type`、`Seed`、`Denoising strength`（≠1 时写入）。
- **模型**：沿采样器上游找到 `CheckpointLoader` / `UNETLoader` 等的模型文件名；去掉扩展名写入 `Model:`，文件哈希写入 `Model hash:`。
- **LoRA / 哈希**：模型与每个 LoRA 文件的 **AutoV2 哈希**（SHA-256 前 12 位十六进制大写）写入 `Lora hashes: "name: HASH, ..."` 与 `Hashes: {"model":"...","LORA:name":"..."}`。
  哈希按 `路径+大小+mtime` 缓存到插件目录 `.ed_civitai_hash_cache.json`：首次保存某个文件会读一遍文件计算哈希（多个 LoRA 时可能有几秒到十几秒），以后瞬时完成。
- 生成的 `parameters` 示例：

```text
masterpiece, ...（真实正向提示词）
Negative prompt: （真实反向提示词，可为空）
Steps: 4, Sampler: Euler, Schedule type: simple, CFG scale: 1, Seed: 976642874912880, Size: 1024x1024, Model hash: 84E75E3E48B9, Model: moss_base_turbo_v1.1_int8_convrot, Lora hashes: "figz_style-Moss: 61E90B4277ED, ...", Version: ComfyUI, Hashes: {"model":"84E75E3E48B9","LORA:figz_style-Moss":"61E90B4277ED",...}
```

只要保存图的上游存在采样器，即使不接任何 ED 元数据输入也会自动写出 `parameters`（Civitai 可识别 lora、提示词、cfg/steps/seed 等）；
不接元数据时不会写 `ed_*` 私有块，但仍保留 `prompt` / `workflow`。把 PNG 拖到 Civitai 的 Gallery → Add Post 即可自动带入生成数据与资源链接。
若不想上传旧图时泄露提示词，请使用其它不写 `parameters` 的保存方式或自行移除元数据后再上传。

## 4. 打开图片读取信息

### 新增：`Load Image with LoRA Info 💬ED`（独立图片导入节点）

最简「打开/上传图片 + 读取」节点（只有 `image` 文件选择/上传一个输入）：

| 输出 | 类型 | 内容与回退顺序 |
|---|---|---|
| `IMAGE` | `IMAGE` | 打开的图像（可直接继续处理/预览） |
| `MASK` | `MASK` | 图像 alpha 通道（若有） |
| `INFO` | `STRING` | `ed_lora_info` 原文；缺失时自动汇总为 `=== IMAGE LORA INFO ===`（Seed / Selected LoRAs / All LoRAs） |
| `SEED` | `INT` | `ed_seed` → A1111 `parameters` 的 `Seed:` → 内嵌 prompt 采样器 seed；未知为 `-1`。注意：Selector `random_seed=0` 的选择器 seed 只在保存时接了 `Selector.SEED (STRING) → Save.used_seed` 才会写入 `ed_seed`；否则读到的是采样器 seed。 |
| `SELECTED_LORAS` | `STRING` | `ed_selected_loras` → 从 `ed_lora_info` 的 `Selected (strength overridden by random):` 段解析 `name: strength`；无则空 |
| `ALL_LORAS` | `STRING` | `ed_all_loras` → 内嵌 API `prompt` 中相关 Power Loader / LoraLoader / LoRA Stacker 行（仅源强度）→ A1111 `parameters` 的 `<lora:...>` 标签 |

### 原有 `Load Image 💬ED`（已扩展，旧槽位不变）

原有 `IMAGE`、`MASK`、`PROMPT_TEXT` 不变，追加同样的 `SEED`、`SELECTED_LORAS`、`ALL_LORAS`、`INFO` 输出，逻辑与上面一致。

## 5. 推荐接线

```text
Power Lora Loader ED.LORA_PIPE → LoRA Weight Normalizer ED.lora_pipe
LoRA Weight Normalizer ED.LORA_PIPE → LoRA Random Selector ED.lora_pipe
LoRA Random Selector ED.MODEL → Context Big.model → KSampler → VAE Decode → Save Image 🔔ED.image_opt

Save Image 🔔ED：
  output_folder  = MOSS/%date:yyyy-MM-dd%
  filename_prefix = moss_%date:HHmmss%（或直接 ComfyUI）
  used_seed      ← LoRA Random Selector ED.SEED
  selected_loras ← LoRA Random Selector ED.SELECTED
  lora_pipe      ← LoRA Random Selector ED.LORA_PIPE（或 Normalizer.LORA_PIPE）
  info           ← Selector.INFO / Normalizer.INFO（可用 Text Concatenate 合并）
  positive_prompt / negative_prompt / model_name ← 可选覆盖

回顾图片：
  Load Image with LoRA Info 💬ED.image → INFO / SEED / SELECTED_LORAS / ALL_LORAS → ShowText / PreviewAny
```

## 6. 限制

- `parameters` 的正向/反向提示词来自静态 prompt 图上的节点值；纯运行时动态文本（如 LLM 生成结果未写回图）需用 `positive_prompt` / `negative_prompt` 覆盖。
- Civitai 资源自动链接依赖文件名能找到对应文件并计算 AutoV2 哈希；缺失文件仍写 `Model:` / LoRA 名但无哈希，无法自动匹配版本。
- `Civitai resources:`（modelVersionId/AIR）未写入；若需要可另行基于 `.civitai.info` 扩展。AutoV2 哈希与 `Lora hashes`/`Hashes` 已按 Civitai / A1111 解析规则提供。
- 回退解析 `prompt` 只能得到源强度；运行时随机/归一化后的最终强度必须靠 `ed_all_loras` / `ed_selected_loras` / `ed_lora_info`（即接上 `lora_pipe` 等输入）。
- 自定义 `ed_*` 文本块仅写入 PNG；JPEG/WebP 未扩展。
