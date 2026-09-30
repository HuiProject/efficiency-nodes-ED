# Krea2 Normalized Attention Guidance ED 简明说明

## 作用

`Krea2 Normalized Attention Guidance ED`（简称 NAG ED）为 Krea2 模型的扩散
注意力阶段增加 Normalized Attention Guidance。它只处理已经得到的 Krea2
模型，不负责加载 checkpoint、LoRA、CLIP 或 VAE。

## 输入：二选一

`CONTEXT` 和 `MODEL` 是互斥的模型来源，必须只连接一个：

| 输入 | 适用情况 |
| --- | --- |
| `CONTEXT` | 推荐。连接包含 `context["model"]` 的 ED 上下文，可保留 LoRA、提示词、VAE、采样参数等流程数据。 |
| `MODEL` | 独立模型流程，输入基础模型或已经应用 LoRA 的 MODEL。 |

有 LoRA 和无 LoRA 都可以使用，节点不会根据 LoRA 名称做判断。

以下情况会直接报错：

- `CONTEXT` 与 `MODEL` 同时连接；
- 两者都没有连接；
- `CONTEXT` 中没有 `model` 字段。

## 推荐连接

### LoRA 后使用（推荐）

```text
模型 -> Power Lora Loader ED
Power Lora Loader ED.CONTEXT -> NAG ED.CONTEXT
NAG ED.CONTEXT -> Context Big ED.base_ctx
Power Lora Loader ED.LORA_PIPE -> Context Big ED.lora_pipe
```

这样 NAG 处理的是已经应用 Power Loader LoRA 的最终模型，后续 Context Big
继续携带同一份 ED 上下文。

### 独立 MODEL 流程

```text
模型或已套 LoRA 的 MODEL -> NAG ED.MODEL
NAG ED.model -> 下游 MODEL 输入
```

MODEL 模式下，优先使用 `model` 输出；CONTEXT 输出只包含包装后的模型，不能
替代一个完整的提示词/采样上下文。

## 输出

| 顺序 | 输出 | 用途 |
| --- | --- | --- |
| 0 | `CONTEXT` | 带有 NAG 包装模型的 ED 上下文，接 `Context Big ED.base_ctx` 等上下文节点。 |
| 1 | `MODEL` | 带有 NAG 包装的模型，接普通 MODEL 输入。 |

节点前端会把 `CONTEXT` 插口显示在最前，并自动修复旧工作流的 socket 索引。

## 参数

- `nag_negative`：NAG 使用的负面 conditioning。
- `phi`：引导强度；设为 `0` 时基本等同关闭 NAG。
- `tau`：归一化温度参数。
- `alpha`：引导混合比例；设为 `0` 时关闭 NAG。
- `sigma_start / sigma_end`：NAG 生效的采样 sigma 区间。

## 速度与模型加载

NAG ED 不会重新加载 checkpoint、UNet、VAE 或 LoRA。它只克隆 ComfyUI 的
`ModelPatcher` 外壳并添加一个 diffusion wrapper，因此不会产生第二次模型加载。

采样速度仍会比不使用 NAG 慢，因为每个采样阶段需要额外计算正/负注意力。这是
NAG 算法本身的计算开销，不是重复加载造成的。ED 版本已将正、负分支在同一
block 内合并为一次 batch 注意力提交，并缓存采样步之间不变的文本融合与位置编码；
这会减少 kernel 调度和重复前处理，但不会把 NAG 的理论注意力 FLOPs 变成零。
日志中会显示 `path=batched`、`text_cache=on`；显存不足时会自动回退到
`path=separate`，不改变功能结果。

要进一步接近无 NAG 的速度，可缩小 `sigma_start / sigma_end` 的生效区间，让
NAG 只作用于部分采样步；或者关闭 NAG 做基线对比。不要把它误判为 checkpoint
或 LoRA 被重复加载。

## 日志与排错

正常执行时会看到类似日志：

```text
[ED-CORE] Krea2 NAG model patched source=CONTEXT ... model_reload=False ...
```

常见错误及处理：

| 错误 | 处理 |
| --- | --- |
| `必需的输入插槽没有连接 - model` | 重启/刷新到最新 ED；当前版本 `MODEL` 已是可选输入。若使用 LoRA 流程，连接 `Power Lora Loader ED.CONTEXT`。 |
| `requires exactly one source` | 只保留 `CONTEXT` 或 `MODEL` 其中一条连接。 |
| `CONTEXT without context['model']` | 换用包含模型的 ED CONTEXT，或直接改接 `MODEL`。 |
| `requires SingleStreamDiT` | 输入不是 Krea2 模型，NAG 不能用于该模型架构。 |
| `already applied` | 不要把同一个 NAG ED 输出再次接回 NAG ED。 |

## 当前 V5 工作流建议

`Krea2_文生图_GGUF_V5.json` 当前采用 CONTEXT-only 连接：

```text
Power Lora Loader ED.CONTEXT
        -> Krea2 Normalized Attention Guidance ED.CONTEXT
        -> Context Big ED.base_ctx
```

此连接方式适合在 LoRA 后应用 NAG，并避免同时连接 `MODEL` 导致二选一校验失败。
