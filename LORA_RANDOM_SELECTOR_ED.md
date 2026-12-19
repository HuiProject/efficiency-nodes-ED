# LoRA Random Selector ED（MODEL / LORA_PIPE / INFO）

`LoRA Random Selector 💬ED` 从 `Power Lora Loader 💬ED (LORA_STACK).LORA_PIPE` 的**启用 LoRA 栈**中随机抽取指定数量的 LoRA，并按各槽位 `Model{i}S~Model{i}E` 随机**覆盖**它们的模型强度；**其余所有 LoRA 全部保留**（不删除、不改名），强度按以下基线保留：

- 连接了同一 `Power Lora Loader ED.LORA_PIPE` 的 `LoRA Weight Normalizer 💬ED` 时：其他 LoRA 保留 Normalizer 的有效强度（normalize 模式下为归一化后的应用强度；被排除行按 `原强度 × 该行倍率`）；blend 模式下仅排除行保留 `原强度 × 倍率`，其余行保留 Power Loader 原强度。
- 未连接 Normalizer 时：其他 LoRA 保留 Power Loader 原始强度。

`remove_unselected_loras` 默认 `false` 保留所有未抽中行；设为 `true` 时删除未抽中行，仅保留随机抽中的行 + 所连 Normalizer **启用**的排除行（排除开关关闭的行不算排除，未抽中同样会删除）。

`use_normalizer_excludes` **只控制随机候选池**：

- 开启（默认）：候选 = Power Loader 启用行减去 Normalizer 启用的排除行（只从 Normalize 的 LoRA 中随机）；排除行继续作为普通保留行留在输出中（按上述基线强度）。
- 关闭：候选 = Power Loader 所有启用行；其他未抽中的行仍按上述基线强度保留（连接 Normalizer 时仍是 Normalizer 有效强度，否则 Power Loader 原强度）。

> 配套可加载工作流：`workflows/ED_LoRA_Random_Selector_Demo.json`。

## 接线

```text
UNETLoader ──> Power Lora Loader ED.model
Power Lora Loader ED.LORA_PIPE ──> LoRA Random Selector ED.lora_pipe
Power Lora Loader ED.LORA_PIPE ──> LoRA Weight Normalizer ED.lora_pipe   （同一管道 = 已连接；提供基线与排除表）
LoRA Random Selector ED.MODEL ──> Context Big ED.model ──> KSampler (Efficient) ED
LoRA Random Selector ED.LORA_PIPE ──> Context Big ED.lora_pipe（可选：输出完整最终栈）
LoRA Random Selector ED.INFO ──> PreviewAny / ShowText（实际 seed、选中行、保留行、固定排除行）
```

### 为什么不能接在 Normalizer 的 MODEL 输出后面？

- `LoRA Random Selector 💬ED` 的输入只有 `lora_pipe`（`ED_LORA_PIPE`），它必须从 `Power Lora Loader 💬ED.LORA_PIPE` 取得启用栈与 `base_model`；`LoRA Weight Normalizer 💬ED` 只输出 `MODEL` / `INFO`，**没有 `LORA_PIPE` 输出**，无法把 `Normalizer.MODEL` 接到 Selector。
- 实现“在 Normalizer 之后随机覆盖”的正确接线是：**Selector 与 Normalizer 都连接同一个 `Power Lora Loader ED.LORA_PIPE`**。Selector 通过隐藏的 `prompt` 识别同一管道上的 Normalizer，按 Normalizer 设置计算全部行的有效基线强度，然后只覆盖抽中行的强度；其余行保持 Normalizer 的有效强度（`use_normalizer_excludes=true` 时排除行不参与随机抽取，但仍保留）。最终使用 `Selector.MODEL` 送入 `Context Big.model`。Normalizer 可保留在图中（其 `INFO` 可接 `PreviewAny` 查看基线），也可以不接其 `MODEL` 输出；如想保留普通归一化与随机直出两条链路，可用 `If/Else` 在 `Normalizer.MODEL`（on_true）与 `Selector.MODEL`（on_false）之间切换。
- 不要把 `Selector.LORA_PIPE` 接到下游 Normalizer 再期望“只覆盖选中行”：Selector 输出的已是最终有效栈（选中行随机 + 其他行基线），再经 Normalizer 会把所有行再次归一化。
- **不使用 `SCRIPT`**：ED 的 `SCRIPT` 是 `XY Plot` 给 `KSampler (Efficient) 💬ED` 的 XY 采样计划；随机强度覆盖属于模型加载层转换（与 `LoRA Weight Normalizer 💬ED` 同类），在节点执行时直接应用并输出 `MODEL`。

## 输入参数

| 参数 | 类型 / 选项 | 说明 |
|---|---|---|
| `lora_pipe` | `ED_LORA_PIPE` | 从 Power Lora Loader ED 读取启用 LoRA 栈（关闭的 Power Loader 行不进入候选与输出；Power Loader 必须连接 `model` 以提供 `base_model`）。 |
| `use_normalizer_excludes` | `BOOLEAN`，默认 `true` | 是否把同一管道所连 `LoRA Weight Normalizer 💬ED` 的启用排除行从**随机候选池**中移除：`true` = 只从 Normalize 的 LoRA 中随机；`false` = 从 Power Loader 所有启用行中随机。无论开关如何，未抽中的 LoRA 都保留基线强度（连接 Normalizer 时为 Normalizer 有效强度，否则 Power Loader 原强度）。找不到已连接 Normalizer 时打印提示并回退为全部启用行。 |
| `remove_unselected_loras` | `BOOLEAN`，默认 `false` | `false`：保留所有未抽中的行（默认）。`true`：删除未抽中行，只保留随机抽中的行 + 所连 `LoRA Weight Normalizer 💬ED` 当前启用的排除行（`exclude_lora_N_toggle` 为开且名称有效；开关关闭的行不算排除，未抽中会被删除）。未连接 Normalizer 时只保留抽中的行。`use_normalizer_excludes=false` 时随机候选为全部启用行，但删除模式仍识别并保留 Normalizer 启用排除行。 |
| `lora_count` | `INT`，默认 `1`，范围 `0–50` | 随机覆盖强度的 LoRA 数量。候选不足时覆盖全部候选并给出 warning；`0` 表示不覆盖任何强度（默认全部行按基线保留；删除模式下只保留固定排除行）。 |
| `rounding` | `整数` / `1位小数点` / `2位小数点`（默认） / `3位小数点` | 随机模型强度的小数位，对均匀采样值做四舍五入（十进制半进位）。 |
| `random_seed` | `INT`，默认 `0`，范围 `0–2147483647` | `0` = 每次运行重新随机（INFO 会打印本次实际使用的 seed，可填回该值复现）；`>0` = 固定种子，相同候选/范围/设置下结果可复现。命名为 `random_seed` 以避免 ComfyUI 自动追加 `control_after_generate` 控件。 |

### 动态范围行（由 `lora_count` 控制）

`lora_count = N` 时节点前端自动生成 N 组数值控件（原生 number 控件，可点击/输入，范围 `-10.00 ~ 10.00`，步进 `0.01`，与 Sweep 的 Model 范围一致）：

| 控件标签 | Prompt 输入名 | 默认值 | 说明 |
|---|---|---|---|
| `Model1S` | `model_1_s` | `0.20` | 第 1 个随机 LoRA 的模型强度下限 |
| `Model1E` | `model_1_e` | `1.00` | 第 1 个随机 LoRA 的模型强度上限 |
| `Model2S` / `Model2E` | `model_2_s` / `model_2_e` | `0.20` / `1.00` | 第 2 个随机 LoRA 的强度范围（依此类推到 `Model{N}S/E`） |

- 第 i 个被抽中的 LoRA 随机强度均匀采样自 `Model{i}S ~ Model{i}E`（若 S > E 自动交换端点），并覆盖该行基线强度。
- 选中结果保持 `Power Lora Loader ED` 的栈顺序排列，第 1 个（栈中最靠前的选中行）用 `Model1S/E`，第 2 个用 `Model2S/E`，以此类推。
- 动态控件是节点自带的序列化控件：随工作流保存/重载恢复数值（兼容 `widgets_values` 尾部成对值与 `widgets_values_named`）。

## 输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `MODEL` | `MODEL` | 从 `pipe.base_model` 应用保留行后的模型：默认包含**全部启用行**（抽中行用随机强度，其余行用基线强度）；`remove_unselected_loras=true` 时仅包含抽中行 + Normalizer 启用排除行。仅模型侧；未改动 CLIP。 |
| `LORA_PIPE` | `ED_LORA_PIPE` | 新管道：`base_model`/`base_clip` 保留原值；`stack` 按原 Power Loader 顺序包含保留行的最终模型强度（抽中行=随机值，其他行=基线值，clip=0）；默认保留全部启用行，`remove_unselected_loras=true` 时只保留抽中行 + Normalizer 启用排除行；`available_loras` 保留原候选列表。可接 `Context Big.lora_pipe` 或 `XY Input: LoRA Sweep 💬ED`。 |
| `INFO` | `STRING` | 报告：`Seed`（fixed/fresh）、`Strength Rounding`、`Baseline Strength Source (other LoRAs)`、`Normalizer Exclude Filter` 与来源节点编号/排除行、`Remove Unselected LoRAs: on/off`、候选与过滤后数量、选中行（槽位/LoRA/随机强度/范围）、`Preserved Other LoRAs`（未抽中的普通保留行及强度）、`Fixed Excluded LoRAs`（排除行 source × multiplier -> applied）、开启删除模式时的 `Removed LoRAs` 列表与 warning。可在控制台或接 `PreviewAny`/`ShowText` 查看。 |

## 随机与基线语义

1. **候选池**：`Power Lora Loader ED.LORA_PIPE.stack` 中的启用行（按 `normalize_name` 去重）；若 `use_normalizer_excludes=true`，减去同一管道所连 `LoRA Weight Normalizer 💬ED` 当前激活的排除行（`exclude_lora_N` 开关关闭的不算）。
2. **基线**：
   - 连接 Normalizer 且 `mode=normalize`：用 Normalizer 的 `build_cell_normalizer_plan` 对完整 Power Loader 栈计算 `applied`，作为所有行的基线（包含行=归一化/舍入后的强度；排除行=`原强度 × 倍率`）。
   - 连接 Normalizer 且 `mode=blend`：排除行取 `applied`（`原强度 × 倍率`）；其余行保留 Power Loader 原强度（blend 会把未排除行合并为单一 LoRA，没有逐行强度可保留）。
   - 未连接 Normalizer：全部行保留 Power Loader 原强度。
3. **抽取**：以 `random_seed` 初始化 `random.Random(seed)`，用 `sample` 无放回抽取 `min(lora_count, 候选数)` 个不同 LoRA，按栈顺序排序。
4. **覆盖**：对第 i 个抽中行，取 `low = min(Model{i}S, Model{i}E)`、`high = max(...)`，`raw = random.uniform(low, high)`，按 `rounding` 四舍五入后覆盖基线强度：
   - `整数`：0 位（如 `0.6→1`、`1.4→1`；半值 `1.5→2`）
   - `1位小数点`：1 位（`0.256→0.3`）
   - `2位小数点`：2 位（`0.256→0.26`、`0.128→0.13`）
   - `3位小数点`：3 位（`0.1235→0.124`）
5. **保留与删除（`remove_unselected_loras`）**：
   - `false`（默认）：所有未抽中行都保留在输出中（抽中行=随机强度，其他行=基线强度）。
   - `true`：仅保留随机抽中的行与 `fixed_excluded_keys`（所连 Normalizer 当前**启用**的排除行）；其余未抽中行从 `MODEL` 与 `LORA_PIPE.stack` 删除，并在 INFO 的 `Removed LoRAs` 列出。
   - 开关关闭的 Normalizer 排除行（`exclude_lora_N_toggle=false`）不进入 `fixed_excluded_keys`：`use_normalizer_excludes=true` 时它们不在随机候选，也没有固定保留，因此删除模式下会被删除；`use_normalizer_excludes=false` 时它们可作为随机候选，只有被抽中才保留。Normalizer 未连接或所有排除行开关关闭时固定集合为空，删除模式只保留抽中的行。
6. **应用**：按 Power Loader 原栈顺序对 `base_model` 依次加载保留行（抽中行随机强度，其他行基线强度；全局绝对路径或 `models/loras` 相对路径均可）。强度为 0 的行保留在最终栈中但不调用加载器。
7. **CLIP**：本节点只随机模型强度，CLIP 不应用也不改动；`LORA_PIPE.stack` 中 clip 记为 0。

## 示例 INFO

```text
=== LoRA RANDOM SELECTOR ===
Seed: 1568740378 (fresh random; input seed=0)
Strength Rounding: 2位小数点
Baseline Strength Source (other LoRAs): LoRA Weight Normalizer #5 (normalize applied strengths)
Normalizer Exclude Filter: on (LoRA Weight Normalizer #5)
Normalizer Excluded LoRAs: 1: Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors
Remove Unselected LoRAs: off (all unselected rows preserved)
Candidate LoRAs (Power Loader enabled): 6
Available Candidates: 5
Filtered By Normalizer Excludes: 1: Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors
Requested LoRAs: 2
Selected LoRAs: 2
Selected (strength overridden by random):
  [1] Moss\figz_style-Moss.safetensors: 0.29 (Model1S~Model1E 0.2~0.8)
  [2] Moss\3dcharacter-moss.safetensors: 0.31 (Model2S~Model2E 0.3~0.7)
Preserved Other LoRAs (not randomized): 3
  [kept] Moss\cinevivid_mossV1.safetensors: 0.600
  [kept] Moss\cinematic_fantasy_moss_v3.safetensors: 0.600
  [kept] Moss\realistic_v1.safetensors: 0.300
Fixed Excluded LoRAs (kept, not randomized): 1
  [fixed] Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors: 1.000 x 1.00 -> 1.000
```

（上例基线来自 Normalizer：target 3.0 时 0.8→1.2、0.4→0.6、0.2→0.3，被抽中行覆盖为随机值后其余行保持 0.6/0.6/0.3。）

## 控制台日志

```text
[ED-CORE] LoRA Random Selector normalizer_excludes=True connected_normalizer=#5 excluded=[...]
[ED-CORE] LoRA Random Selector seed=1568740378 requested=2 candidates=5 filtered_by_normalizer=1 preserved_other=3 fixed_excluded=1 baseline=LoRA Weight Normalizer #5 (normalize applied strengths) normalizer_excludes=True rounding=2位小数点 pipe=<fp>
[ED-CORE] LoRA Random Selector applied selected=[...] strengths=[0.29, 0.31] preserved_other=3 fixed=[('Moss\...4step...', 1.0)] pipe_fingerprint=<fp>
[ED-UI] Random Selector range widget created { node: ..., index: 1, side: 's', label: 'Model1S' }
[ED-UI] Random Selector rows restored { node: ..., count: 2, rows: [1, 2], restoredAny: true }
```

## 与 Normalizer / XY Sweep 的搭配

- **Normalizer 同源连接作为基线/排除表（推荐）**：`Power Loader.LORA_PIPE` 同时接到 `Normalizer.lora_pipe` 与 `Random Selector.lora_pipe`；`Selector.MODEL → Context Big.model`；`Selector.LORA_PIPE → Context Big.lora_pipe`（可选）。Selector 覆盖抽中 2 行的强度，其余行保留 Normalizer 有效强度；`use_normalizer_excludes=true` 时排除行不参与随机但仍保留。完整示例见 `workflows/ED_LoRA_Random_Selector_Demo.json`。
- **无 Normalizer 直接随机覆盖**：`Power Loader.LORA_PIPE → Random Selector.lora_pipe → Random Selector.MODEL → Context Big.model`；未抽中的行保留 Power Loader 原强度。
- **原 Normalizer 链路与随机直出并存**：`Power Loader.LORA_PIPE` 分两路给 Normalizer 与 Selector；用 `If/Else` 在 `Normalizer.MODEL`（on_true）与 `Selector.MODEL`（on_false）间切换。不要把 `Normalizer.MODEL` 接到 `Selector.lora_pipe`。
- **XY Sweep**：把 `Selector.LORA_PIPE` 接到 Sweep 时，Sweep 的候选/扫描目标是 Selector 的最终栈；通常保持 XY Sweep 直接接 `Power Loader.LORA_PIPE` 更稳定。本节点不参与 `apply_normalizer` 开关逻辑。

## 边界与兼容

- `lora_pipe` 不是 `ED_LORA_PIPE` 或 `base_model` 为空：抛出带中文说明的 `ValueError`，不会静默通过。
- Power Loader 栈为空、全部候选被排除、`lora_count=0`：不覆盖任何强度；默认所有启用行按基线保留；`remove_unselected_loras=true` 时仅保留 Normalizer 启用排除行（无固定排除行则输出空栈）；INFO 给出 warning。
- `lora_count` 超过候选数：覆盖全部候选，其余行按保留/删除模式处理；INFO warning 标注 `requested N ... randomizing M`。
- 范围端点超过 `-10~10` 会被夹取；非法/缺失回退默认 `0.2 / 1.0`；`Model{i}S > Model{i}E` 会自动按低~高采样。
- 动态控件按 `lora_count` 增删并重排节点高度；旧存档若缺少 `model_{i}_s/e` 使用默认范围恢复；`widgets_values_named` 存在时优先按名称恢复。
- 重复栈行按 `normalize_name` 去重（保留首次出现行），INFO 给出 duplicate warning。

## 测试

```powershell
$env:PYTHONPATH = "I:\ComfyUI\ComfyUI"
I:\ComfyUI\python\python.exe -m unittest test_lora_random_selector_ed -v   # 在 efficiency-nodes-ED 目录运行
```

测试在 `test_lora_random_selector_ed.py`（32 项）：舍入别名、半进位、范围解析/夹取/交换、固定与随机 seed、独占抽样与栈顺序、槽位范围映射、`use_normalizer_excludes` 仅过滤候选且保留全部行、Normalizer 同源基线（normalize/blend/未连接/开关关闭）、固定排除行与原强度×倍率、`remove_unselected_loras` 删除未抽中行/保留选中行与启用排除行/排除开关关闭不识别、保留行与 INFO 文本，以及节点 `INPUT_TYPES`/返回值契约与 `select_random` 管道输出集成检查。
