# 图像 LoRA 元数据：Save Image 🔔ED / Load Image 💬ED

生成图片时把「实际 seed、抽中的 LoRA 及强度、全部 LoRA 及强度、INFO 文本」写入 PNG 元数据；
之后用 **Load Image 💬ED（打开/上传图片）** 即可直接读回并显示。其它保存节点若只写了 A1111
`parameters` 或内嵌 API `prompt`，打开图片节点也有尽力回退解析。

## 1. 保存：Save Image 🔔ED（新增可选输入）

原有 `context_opt` / `image_opt` / `filename_prefix` 保持不变。新增可选输入均可不接；
**不接任何新输入时行为与旧版一致**（仅写 `prompt` / `workflow`，不写 `parameters` 与 `ed_*`）。

| 输入 | 类型 | 写入内容 | 推荐接线 |
|---|---|---|---|
| `used_seed` | `INT`（默认 `-1` = 不写入） | `ed_seed` 与 `parameters` 的 `Seed:` | `LoRA Random Selector ED.SEED`（实际使用的随机 seed） |
| `lora_pipe` | `ED_LORA_PIPE` | `ed_all_loras`（每行 `name: strength`） | `Selector.LORA_PIPE` 或 `Normalizer.LORA_PIPE`（最终有效栈） |
| `selected_loras` | `STRING`（forceInput） | `ed_selected_loras` | `Selector.SELECTED` |
| `info` | `STRING`（forceInput） | `ed_lora_info` | `Selector.INFO` / `Normalizer.INFO`（可拼接多条） |

> 输入命名为 `used_seed`（不是 `seed`），避免 ComfyUI 自动追加 `control_after_generate` 控件导致序列化错位。

写入的 PNG 文本块：

| PNG 关键字 | 内容 |
|---|---|
| `ed_seed` | 实际 seed（纯数字文本，如 `364974507`） |
| `ed_selected_loras` | 抽中行，如 `Moss\figz_style-Moss.safetensors: 0.24` |
| `ed_all_loras` | 管道内全部行及最终强度（`name: strength` 每行一条） |
| `ed_lora_info` | 传入的完整 INFO 文本（原样保存） |
| `parameters` | A1111 风格摘要：`Selected LoRAs:` / `All LoRAs:` / `LoRA Info:` 正文 + 末行 `Steps: 0, Sampler: N/A, CFG scale: 1.0, Seed: <used_seed>, Size: WxH, Model: Efficiency Nodes ED, Version: ComfyUI`。通用图像信息查看器（如 Image Saver 的 `Load Image with Metadata`）可直接显示；也可被 A1111 解析器读取 `Seed` |
| `prompt` / `workflow` | 原有 ComfyUI 元数据（保持不变） |

## 2. 打开图片：Load Image 💬ED（新增输出）

保留原有 `IMAGE`、`MASK`、`PROMPT_TEXT`（前 3 个输出槽位不变，旧连线不受影响），追加：

| 输出 | 类型 | 说明与回退顺序 |
|---|---|---|
| `SEED` | `INT` | `ed_seed` → `parameters` 的 `Seed:` → 内嵌 API `prompt` 中采样器节点的 `seed` / `noise_seed`；都没有返回 `-1`。若 Selector 用 `random_seed=0`，只有保存时写了 `ed_seed` 才能准确还原（K 采样器的 seed 不是选择器的 seed）。 |
| `SELECTED_LORAS` | `STRING` | `ed_selected_loras` → 从 `ed_lora_info` 里 Selector 报告的 `Selected (strength overridden by random):` 段解析 `name: strength`；没有则空字符串。 |
| `ALL_LORAS` | `STRING` | `ed_all_loras` → 内嵌 API `prompt` 中的 LoRA 行（`Power Lora Loader` 的启用 `lora_N`、`LoraLoader`/`LoraLoaderModelOnly`、`LoRA Stacker`；**仅为源强度，不含运行时归一化/随机结果**）→ A1111 `parameters` 的 `<lora:name:weight>` 标签。 |
| `INFO` | `STRING` | `ed_lora_info`（原样返回，可含 Selector / Normalizer 完整报告）；若缺失但有其它元数据，则自动汇总： |

`INFO` 自动汇总格式（无 `ed_lora_info` 时）：

```text
=== IMAGE LORA INFO ===
Seed: 364974507
Selected LoRAs: 2
  Moss\figz_style-Moss.safetensors: 0.5
  Moss\cinematic_fantasy_moss_v3.safetensors: 1.0
All LoRAs: 6
  Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors: 1
  ...
```

## 3. 推荐接线

```text
Power Lora Loader ED.LORA_PIPE → LoRA Weight Normalizer ED.lora_pipe
LoRA Weight Normalizer ED.LORA_PIPE → LoRA Random Selector ED.lora_pipe
LoRA Random Selector ED.MODEL → Context Big.model → KSampler → VAE Decode → Save Image 🔔ED.image_opt

Save Image 🔔ED 元数据输入：
  used_seed      ← LoRA Random Selector ED.SEED      (INT)
  selected_loras ← LoRA Random Selector ED.SELECTED  (STRING)
  lora_pipe      ← LoRA Random Selector ED.LORA_PIPE (或 Normalizer.LORA_PIPE)
  info           ← LoRA Random Selector ED.INFO（可再与 Normalizer.INFO 合并后用 Text Concatenate 传入）
```

回顾图片：在 **Load Image 💬ED** 选择已保存的图片，接 `ShowText` / `PreviewAny` 查看 `INFO`、`SELECTED_LORAS`、`ALL_LORAS`，或把 `SEED` 接回节点/文件名；用其它查看器（如 Image Saver 的 `Load Image with Metadata`）能看到 `parameters` 摘要。

## 4. 限制

- `parameters` 是摘要格式（`Steps: 0, Sampler: N/A` 为占位），不包含完整正向/负向提示词；需要 A1111 全量参数时请继续使用 Image Saver 节点。
- 回退解析 `prompt` 只能得到保存时写入的源强度；运行时随机/归一化后的最终强度必须靠 `ed_all_loras` / `ed_selected_loras` / `ed_lora_info`。
- 仅 PNG 保存上述自定义文本块；JPEG/WebP 未扩展。
