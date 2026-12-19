# ED LoRA Sweep

`XY Input: LoRA Sweep 💬ED` is the **consistent immutable-stack** XY path.
It is intentionally different from `XY Input: LoRA Plot`.

The node reads `Power Lora Loader 💬ED (LORA_STACK).LORA_PIPE`, records the
ordered base stack, and creates a plan. For every XY cell, the sampler starts
again from `lora_pipe.base_model/base_clip`, applies the entire stack exactly
once, and replaces only the selected rows' strengths. The same stack and seed
therefore match a normal Power Loader run at equivalent strengths.

## apply_normalizer 布尔开关

`XY Input: LoRA Sweep 💬ED`（以及 `XY Input: LoRA Plot`）在 `batch_count`
之前提供 `apply_normalizer` 布尔参数，默认 `false`：

- `false`：保持本文上面的原始行为，仅扫描目标强度被覆盖，其余 LoRA 保持
  Power Loader 原始强度，Normalizer 不参与。
- `true`（参数 bar 高亮为黄色）：每个单元格先构建覆盖后的完整栈，再套用
  工作流中 `LoRA Weight Normalizer 💬ED` 的映射设置：
  - 排除行：最终强度 = 扫描强度 × 该行倍率（如 0.5 倍率，0.2~0.8 → 0.1~0.4）；
  - Normalize 行：按该单元格栈执行 `min_strength_map` / `target_weight` /
    `rounding_normalize`（如映射系数 0.5 时，0.4~0.6 → 0.2~0.3）；
  - `LoRA Plot` 在该开关为 true 时从原始 `pipe.base_model` 全栈重建（不再叠加到
    已应用的 `context.model` 上）；`blend` 模式按 Normalizer 的排除行 + 合并规则执行。
- 配置自动从执行 prompt 中的 Normalizer 节点读取（找不到时回退原行为并打印
  `[XY-ED-NORM]` 日志）。

## Wiring

```text
Power Loader ED.LORA_PIPE → LoRA Sweep ED.lora_pipe
LoRA Sweep ED.XY_AXIS → XY Plot.X or XY Plot.Y
XY Plot.SCRIPT → KSampler ED.script
Power Loader ED.CONTEXT → Efficient Loader ED.context_opt → KSampler ED.context
```

Use one Sweep node for X and another for Y to make a 4×4 grid. The `axis`
selector is explicit: `X Model`, `X Clip`, `Y Model`, `Y Clip`, `X Model and
Clip`, or `Y Model and Clip`. The first word chooses the grid direction and
the remaining words choose whether Model, CLIP, or both strengths are swept.
The legacy values `X` and `Y` remain accepted as aliases for `X Model` and
`Y Clip`.
Each node has its own selected rows/ranges and its `batch_count` is shared by
all rows in that node. Targets must be enabled in the actual `lora_pipe` (an
enabled target may have strength `0`, allowing a zero-to-positive sweep).

Each selected row stores six values (the selector/toggle plus two ranges):

```text
scan_lora_name_N
scan_lora_N_toggle
scan_lora_first_strength_N       # Model 起
scan_lora_last_strength_N        # Model 止
scan_lora_clip_first_strength_N  # CLIP 起
scan_lora_clip_last_strength_N   # CLIP 止
```

The frontend renders four independent native number widgets: `Model S`,
`Model E`, `Clip S`, and `Clip E` (`S` = Start, `E` = End). Keeping Start and
End separate preserves reliable mouse focus and direct editing on ComfyUI
0.30.2. The inactive range is hidden according to `axis`; both ranges are
shown only for the `Model and Clip` modes.

Old four-value rows are still accepted. Their CLIP range is initialized from
the Model range, so existing workflows keep their previous output until the
new CLIP controls are edited. Plot-style `scan_lora_y_*` aliases are also
accepted when present in an early migration save.

Each row's LoRA selector is a single node-owned bar combining the Power
Loader-style enable toggle and dropdown. Existing saved combo/toggle rows are
upgraded to this same bar when the workflow opens; the serialized backend
fields remain `scan_lora_name_N` and `scan_lora_N_toggle` for compatibility.

## Outputs

- `SCRIPT`: direct one-axis execution plan for a KSampler ED script input.
- `XY_LORA_PLAN`: an internal backend plan (`EDLoraSweepPlan`). It owns the
  immutable pipe, target rows and cell reconstruction rules. Usually leave it
  unconnected; it is not an image/model output.
- `XY_AXIS`: connect this to `XY Plot.X` or `.Y` for a grid.

Relevant runtime log entries:

```text
[XY-ED-STACKER] count=... enabled_rows=...
[XY-ED-V2] plan targets=... axis_mode=model/clip model_ranges=... clip_ranges=...
[XY-ED-V2] cell=(row,column) ... mode=immutable
```

`CStr` only affects LoRAs that contain text-encoder/CLIP weights. Many Anima
LoRAs contain UNet-only weights; for those files changing CLIP strength is
correctly a no-op, while the same control works on a LoRA that includes CLIP
weights.
