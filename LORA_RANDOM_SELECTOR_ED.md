# LoRA Random Selector ED（MODEL / LORA_PIPE / INFO）

`LoRA Random Selector 💬ED` 从 `Power Lora Loader 💬ED (LORA_STACK).LORA_PIPE` 的**启用 LoRA 栈**中随机选择指定数量的 LoRA，并为每个槽位随机生成模型强度；可选识别 `LoRA Weight Normalizer 💬ED` 的排除行，只从 Normalize 的 LoRA 中抽取。

## 接线

```text
UNETLoader ──> Power Lora Loader ED.model
Power Lora Loader ED.LORA_PIPE ──> LoRA Random Selector ED.lora_pipe
LoRA Random Selector ED.MODEL ──> Context Big ED.model（或 If/Else on_true / KSampler）
LoRA Random Selector ED.LORA_PIPE ──> LoRA Weight Normalizer ED.lora_pipe（可选：对随机子栈继续归一化）
LoRA Random Selector ED.INFO ──> PreviewAny / ShowText（查看 seed 与抽中结果）
```

- 输入 `lora_pipe` 必须是 `ED_LORA_PIPE`（来自 `Power Lora Loader 💬ED` 的 `LORA_PIPE`，也可经 `Context Big 💬ED` 透传）。
- **不使用 `SCRIPT`**：ED 的 `SCRIPT` 是 `XY Plot` 给 `KSampler (Efficient) 💬ED` 的 XY 采样计划；随机 LoRA 属于模型加载层转换（与 `LoRA Weight Normalizer 💬ED` 同类），在节点执行时直接应用并输出 `MODEL`。
- 输出 `LORA_PIPE` 是携带本次随机子栈的新 `ED_LORA_PIPE`（`base_model` 仍为原始基础模型，`stack` 仅含本次抽中的 LoRA 与随机模型强度，CLIP 强度为 0、CLIP 未改动）。把它接到 `LoRA Weight Normalizer 💬ED.lora_pipe` 即可只对随机抽中的子集继续做归一化/最低值映射；也可接到 `XY Input: LoRA Sweep 💬ED.lora_pipe` 对随机子栈扫描（但同一工作流里 Sweep 的候选/随机语义按 Sweep 自身设置执行）。
- 也可直接把随机节点的 `MODEL` 接到 `Context Big.model` / `KSampler`，不使用 Normalizer。

## 输入参数

| 参数 | 类型 / 选项 | 说明 |
|---|---|---|
| `lora_pipe` | `ED_LORA_PIPE` | 从 Power Lora Loader ED 读取启用 LoRA 栈（关闭的 Power Loader 行不进入候选池；Power Loader 必须连接 `model` 以提供 `base_model`）。 |
| `use_normalizer_excludes` | `BOOLEAN`，默认 `true` | 是否读取工作流中 `LoRA Weight Normalizer 💬ED` 的启用排除行（`exclude_lora_N` 开关为开且名称有效）：开启时把排除行从候选中移除，**只从 Normalize 的 LoRA 中随机**；关闭时忽略 Normalizer，从 Power Loader 所有启用行中随机。工作流中找不到 Normalizer 时打印提示并回退为全部启用行。 |
| `lora_count` | `INT`，默认 `1`，范围 `0–50` | 随机选择的 LoRA 数量。候选不足时选中全部候选并给出 warning；`0` 表示不选 LoRA（直通基础模型）。 |
| `rounding` | `整数` / `1位小数点` / `2位小数点`（默认） / `3位小数点` | 随机模型强度的小数位，对均匀采样值做四舍五入（十进制半进位）。 |
| `random_seed` | `INT`，默认 `0`，范围 `0–2147483647` | `0` = 每次运行重新随机（INFO 会打印本次实际使用的 seed，可填回该值复现）；`>0` = 固定种子，相同候选/范围/设置下结果可复现。命名为 `random_seed` 以避免 ComfyUI 自动追加 `control_after_generate` 控件。 |

### 动态范围行（由 `lora_count` 控制）

`lora_count = N` 时节点前端自动生成 N 组数值控件（原生 number 控件，可点击/输入，范围 `-10.00 ~ 10.00`，步进 `0.01`，与 Sweep 的 Model 范围一致）：

| 控件标签 | Prompt 输入名 | 默认值 | 说明 |
|---|---|---|---|
| `Model1S` | `model_1_s` | `0.50` | 第 1 个随机 LoRA 的模型强度下限 |
| `Model1E` | `model_1_e` | `1.00` | 第 1 个随机 LoRA 的模型强度上限 |
| `Model2S` / `Model2E` | `model_2_s` / `model_2_e` | `0.50` / `1.00` | 第 2 个随机 LoRA 的强度范围（依此类推到 `Model{N}S/E`） |

- 第 i 个被选中的 LoRA 随机强度均匀采样自 `Model{i}S ~ Model{i}E`（若 S > E 自动交换端点）。
- 选中结果保持 `Power Lora Loader ED` 的栈顺序排列，第 1 个（栈中最靠前的选中行）用 `Model1S/E`，第 2 个用 `Model2S/E`，以此类推。
- 动态控件是节点自带的序列化控件：随工作流保存/重载恢复数值（兼容 `widgets_values` 尾部成对值与 `widgets_values_named`）。

## 输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `MODEL` | `MODEL` | 从 `pipe.base_model` 重新应用本次随机选中的 LoRA 与随机模型强度后的模型（仅模型侧；未改动 CLIP）。 |
| `LORA_PIPE` | `ED_LORA_PIPE` | 新管道：`base_model`/`base_clip` 保留原值，`stack` 为本次选中的 `(name, random_strength, 0.0)`，`available_loras` 保留原 Power Loader 候选列表。可接 `LoRA Weight Normalizer 💬ED` 继续归一化随机子栈。 |
| `INFO` | `STRING` | 报告：`Seed`（fixed/fresh）、`Strength Rounding`、`Normalizer Exclude Filter` 与来源节点编号/排除行、候选与过滤后数量、选中的槽位/LoRA/最终强度/范围、warning。可在控制台或接 `PreviewAny`/`ShowText` 查看。 |

## 随机与四舍五入语义

1. **候选池**：`Power Lora Loader ED.LORA_PIPE.stack` 中的启用行（按 `normalize_name` 去重）；若 `use_normalizer_excludes=true`，再减去 `LoRA Weight Normalizer 💬ED` 当前激活的排除行（排除行开关关闭的不算）。
2. **抽取**：以 `random_seed` 初始化 `random.Random(seed)`，用 `sample` 无放回抽取 `min(lora_count, 候选数)` 个不同 LoRA，按栈顺序排序。
3. **强度**：对第 i 个选中行，取 `low = min(Model{i}S, Model{i}E)`、`high = max(...)`，`raw = random.uniform(low, high)`，再按 `rounding` 四舍五入：
   - `整数`：0 位（如 `0.6→1`、`1.4→1`；半值 `1.5→2`）
   - `1位小数点`：1 位（`0.256→0.3`）
   - `2位小数点`：2 位（`0.256→0.26`、`0.128→0.13`）
   - `3位小数点`：3 位（`0.1235→0.124`）
4. **应用**：按选中顺序对 `base_model` 依次加载 LoRA（全局绝对路径或 `models/loras` 相对路径）；强度为 0 的行仍保留在 `LORA_PIPE.stack` 中但不调用加载器。
5. **CLIP**：本节点只随机模型强度，CLIP 不应用也不改动；`LORA_PIPE.stack` 中 clip 记为 0。

## 示例 INFO

```text
=== LoRA RANDOM SELECTOR ===
Seed: 424242 (fixed)
Strength Rounding: 2位小数点
Normalizer Exclude Filter: on (LoRA Weight Normalizer #1596)
Normalizer Excluded LoRAs: 1: Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors
Candidate LoRAs (Power Loader enabled): 6
Available Candidates: 5
Filtered By Normalizer Excludes: 1: Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors
Requested LoRAs: 2
Selected LoRAs: 2
Selected:
  [1] Moss\figz_style-Moss.safetensors: 0.73 (Model1S~Model1E 0.4~0.9)
  [2] Moss\cinevivid_mossV1.safetensors: 0.58 (Model2S~Model2E 0.3~0.7)
```

## 控制台日志

```text
[ED-CORE] LoRA Random Selector normalizer_excludes=True source=#1596 excluded=[...]
[ED-CORE] LoRA Random Selector seed=424242 requested=2 candidates=5 filtered_by_normalizer=1 normalizer_excludes=True rounding=2位小数点 pipe=<fp>
[ED-CORE] LoRA Random Selector applied selected=[...] strengths=[0.73, 0.58] pipe_fingerprint=<fp>
[ED-UI] Random Selector range widget created { node: ..., index: 1, side: 's', label: 'Model1S' }
[ED-UI] Random Selector rows restored { node: ..., count: 2, rows: [1, 2], restoredAny: true }
```

## 与 Normalizer / XY Sweep 的搭配

- **先随机再归一化**：`Power Lora Loader ED.LORA_PIPE → LoRA Random Selector.lora_pipe`；`Random.LORA_PIPE → Normalizer.lora_pipe`；`Normalizer.MODEL → Context Big.model`。若 Normalizer 仍有排除行，随机节点可在 `use_normalizer_excludes=true` 时先排除它们；Normalizer 拿到随机子栈后按自己的 `target_weight` / `min_strength_map` 重新归一化抽中的 LoRA。注意 Normalizer 的排除行若不在随机子栈里会被视为未知/无操作但不会报错。
- **直接随机出图**：`Power Loader.LORA_PIPE → Random.lora_pipe → Random.MODEL → Context Big.model`；`Random.INFO → PreviewAny`。
- **随机 + XY Sweep**：若把 `Random.LORA_PIPE` 接到 Sweep，Sweep 的候选/扫描目标是随机子栈（可能每次运行不同）；通常保持 XY Sweep 直接接 `Power Loader.LORA_PIPE` 更稳定。本节点不参与 `apply_normalizer` 开关逻辑。

## 边界与兼容

- `lora_pipe` 不是 `ED_LORA_PIPE` 或 `base_model` 为空：抛出带中文说明的 `ValueError`，不会静默通过。
- Power Loader 栈为空 / 全部被 Normalizer 排除 / `lora_count=0`：输出基础模型与空 `LORA_PIPE.stack`，INFO 给出 warning。
- `lora_count` 超过候选数：选中全部候选，INFO warning 标注 `requested N ... selecting M`。
- 范围端点超过 `-10~10` 会被夹取；非法/缺失回退默认 `0.5 / 1.0`；`Model{i}S > Model{i}E` 会自动按低~高采样。
- 动态控件按 `lora_count` 增删并重排节点高度；旧存档若缺少 `model_{i}_s/e` 使用默认范围恢复；`widgets_values_named` 存在时优先按名称恢复。

## 测试

```powershell
$env:PYTHONPATH = "I:\ComfyUI\ComfyUI"
I:\ComfyUI\python\python.exe -m unittest test_lora_random_selector_ed -v   # 在 efficiency-nodes-ED 目录运行
```

纯逻辑测试在 `test_lora_random_selector_ed.py`（21 项）：舍入别名、半进位、范围解析/夹取/交换、固定与随机 seed、独占抽样与栈顺序、槽位范围映射、Normalizer 排除过滤、候选不足/空集/重复行、INFO 文本，以及节点 `INPUT_TYPES`/返回值契约与 `select_random` 管道输出集成检查。
