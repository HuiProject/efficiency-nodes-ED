# LoRA Random Selector ED（MODEL / LORA_PIPE / INFO / SEED / SELECTED）

`LoRA Random Selector 💬ED` 从上游 `ED_LORA_PIPE` 中随机抽取 `lora_count` 个 LoRA，并按各槽位
`Model{i}S~Model{i}E` 随机**覆盖**它们的模型强度；其余所有行保持上游管道的强度作为基线
（不删除、不改名）。

推荐线性接线（不并线）：

```text
Power Lora Loader ED → LoRA Weight Normalizer ED → LoRA Random Selector ED
```

也可以跳过 Normalizer：`Power Lora Loader ED.LORA_PIPE → LoRA Random Selector ED.lora_pipe`，
此时没有锁定排除行，所有启用行都可随机。

`workflows/ED_LoRA_Random_Selector_Demo.json` 是可直接加载的线性演示（6 行 Power Loader →
Normalizer → Selector → Context Big → KSampler）。

## 接线

### 线性链（推荐）：先 Normalizer，再 Random Selector

```text
UNETLoader ──> Power Lora Loader ED.model
Power Lora Loader ED.LORA_PIPE ──> LoRA Weight Normalizer ED.lora_pipe
LoRA Weight Normalizer ED.LORA_PIPE ──> LoRA Random Selector ED.lora_pipe
LoRA Weight Normalizer ED.INFO ──> PreviewAny / ShowText（归一化明细）
LoRA Random Selector ED.MODEL ──> Context Big.model ──> KSampler (Efficient) ED
LoRA Random Selector ED.LORA_PIPE ──> Context Big.lora_pipe（可选：最终有效栈）
LoRA Random Selector ED.INFO / SEED / SELECTED ──> ShowText / PreviewAny / Save Image 🔔ED
```

- Normalizer 输出 `LORA_PIPE`：normalize 模式下包含全部行的最终有效强度（参与行=归一化 /
  `min_strength_map` / 舍入后的强度；排除行=`原强度 × 该行倍率`），并在管道对象上附带锁定元数据
  `ed_locks`（`excluded_keys` / `excluded_names` / `excluded_strengths` / `source_node` / `mode` /
  `source_strengths`，其中 `source_strengths` 是进入 Normalizer 之前的每行原强度，供下游
  `apply_normalizer=true` 重建栈使用）。
- Selector 直接读取上游管道的 `stack` 作为基线，并读取 `ed_locks`：
  - `use_normalizer_excludes=true`（默认）：Normalizer 锁定的排除行不进入随机候选，继续固定保留在
    输出中（强度=Normalizer 已应用的强度，**不会再次乘倍率**）；只从参与归一化的行中抽取；
  - `use_normalizer_excludes=false`：管道内全部行（含原本被 Normalizer 排除的行）都可抽取；
  - 抽中的 `lora_count` 行用随机强度覆盖基线，其余行保持 Normalizer 后的基线强度；
  - `apply_normalizer=true` 时忽略已映射的管道强度，改用 `ed_locks.source_strengths`（归一化前的
    Power Loader 原强度）重建随机后的栈再映射一次：未抽中行=原强度、抽中行=随机强度、排除行=锁定强度；
  - `remove_unselected_loras=true` 时只保留抽中行 + 锁定的排除行。
- 如果 Normalizer 是 `blend` 模式：参与行已合并成单个 LoRA，`LORA_PIPE` 只携带固定的排除行；
  此时线性接 Selector 只能随机排除行（通常仅用于 `normalize` 链）。
- Selector 输出的 `LORA_PIPE` 会继续携带 `ed_locks`，便于下游元数据 / 后续节点识别锁定行。

### 直接接 Power Loader（无 Normalizer）

```text
Power Lora Loader ED.LORA_PIPE ──> LoRA Random Selector ED.lora_pipe
LoRA Random Selector ED.MODEL ──> Context Big.model
```

没有锁定元数据、也没有 Normalizer 时：`use_normalizer_excludes=true` 与 `false` 的效果相同——
全部启用行都是候选（`INFO` 会提示 `no connected LoRA Weight Normalizer`），未抽中行保留
Power Loader 原始强度。

### 旧存档兼容（Selector → Normalizer / 并线）

旧版接线仍可工作，但属于兼容回退，不再作为推荐方案：

| 旧接线 | 回退行为 |
|---|---|
| `Power Loader.LORA_PIPE → Selector → Normalizer`（Normalizer 在下游） | 从执行 prompt 识别下游 Normalizer：`use_normalizer_excludes=true` 时其排除行不参与随机；未抽中行与固定排除行在 `LORA_PIPE` 中保留 **Power Loader 源强度**（`Baseline Strength Source: ... downstream will normalize`），让下游 Normalizer 只应用一次归一化 / 倍率。 |
| `Power Loader.LORA_PIPE` 同时接 Selector 与 Normalizer（并线） | 从 prompt 识别同源 Normalizer：以它的 normalize/blend 有效强度作为其他行的基线。 |
| Normalizer 已在上游但管道丢失 `ed_locks` | 仍可用管道现有强度作为基线，并从 prompt 读取排除行用于候选过滤 / 固定保留。 |

> **为什么设计为线性？** `LoRA Weight Normalizer ED` 直接输出 `LORA_PIPE`，无需把 Normalizer 与
> Selector 并线；也不应把 `Selector.lora_pipe` 接到 `Normalizer.MODEL`（MODEL 是模型对象，不是管道）。
> 线性链数据流单向清晰：Power Loader 栈 → 归一化/排除 → 随机覆盖 → Context Big / KSampler。
> 旧图可通过上面的回退逻辑继续运行，但新图建议直接按线性链接线。
>
> **不使用 `SCRIPT`**：ED 的 `SCRIPT` 是 `XY Plot` 给 `KSampler (Efficient) ED` 的 XY 采样计划；随机/归一化
> 属于模型加载层转换，在节点执行时直接应用并输出 `MODEL`。

## 输入参数

| 参数 | 类型 / 选项 | 说明 |
|---|---|---|
| `lora_pipe` | `ED_LORA_PIPE` | 上游管道：推荐接 `LoRA Weight Normalizer ED.LORA_PIPE`；或直接接 `Power Lora Loader ED.LORA_PIPE`。`base_model` 由管道携带（Power Loader 必须连接 `model`）。 |
| `apply_normalizer` | `BOOLEAN`，默认 `false`（参数栏变黄表示 `true`） | **与 `XY Input: LoRA Sweep / LoRA Plot` 同语义**：`false` 保持当前行为（随机覆盖选中行强度，其余行保留管道基线；上游 Normalizer 的归一化已生效）。`true` 时把随机覆盖后的栈按工作流中 `LoRA Weight Normalizer ED` 的配置重新映射一次：线性接线（`Normalizer → Selector`，带 `ed_locks`）用锁元数据里的 `source_strengths`（归一化前原强度）重建栈——未抽中行=原强度、抽中行=随机强度、排除行=已应用锁定强度（倍率按 1.0 不重复乘），再按 `min_strength_map`（优先）/ `target_weight` / `rounding_normalize` 映射并舍入，排除行按 `rounding_exclude`；直接 `Power Lora Loader → Selector` 时以 Power Loader 原栈为基线，由本节点独立完成归一化。找不到 Normalizer 配置时打印警告并回退为随机-only。 |
| `use_normalizer_excludes` | `BOOLEAN`，默认 `true` | 是否把上游 Normalizer 锁定的排除行从随机候选池中排除。开启时排除行不参与随机并固定保留；关闭时所有行都可抽取。旧接线经 prompt 回退识别 Normalizer 时含义相同。 |
| `remove_unselected_loras` | `BOOLEAN`，默认 `false` | `false`：保留所有未抽中行。`true`：删除未抽中行，只保留随机抽中的行 + 上游 Normalizer 启用的固定排除行（`exclude_lora_N_toggle` 关闭的行不算排除，未抽中会被删除；无排除行时只保留抽中行）。 |
| `lora_count` | `INT`，默认 `1`，范围 `0–50` | 随机覆盖强度的 LoRA 数量；候选不足时覆盖全部候选并给出 warning；`0` 表示不覆盖任何强度。 |
| `rounding` | `整数` / `1位小数点` / `2位小数点`（默认） / `3位小数点` | 随机强度的小数位（对均匀采样值十进制半进位）。 |
| `random_seed` | `INT`，默认 `0`，范围 `0–2147483647` | `0` = 每次运行重新随机（实际 seed 见 `INFO` 与 `SEED` 输出）；`>0` = 固定种子可复现。命名为 `random_seed` 以避免 ComfyUI 自动追加 `control_after_generate`。 |

### 动态范围行（由 `lora_count` 控制）

`lora_count = N` 时前端自动生成 N 组原生数值控件（范围 `-10.00 ~ 10.00`，步进 `0.01`）：

| 控件标签 | Prompt 输入名 | 默认值 | 说明 |
|---|---|---|---|
| `Model1S` / `Model1E` | `model_1_s` / `model_1_e` | `0.20` / `1.00` | 第 1 个随机 LoRA 的模型强度下限 / 上限 |
| `Model2S` / `Model2E` | `model_2_s` / `model_2_e` | `0.20` / `1.00` | 第 2 个随机 LoRA 的强度范围（依此类推到 `Model{N}S/E`） |

- 第 i 个被抽中的 LoRA 在 `Model{i}S ~ Model{i}E` 间均匀采样（S > E 自动交换端点），按 `rounding` 舍入后覆盖基线强度。
- 选中顺序按上游 `stack` 顺序分配槽位：最靠前的抽中行用 `Model1`，其次 `Model2`，以此类推。
- 动态控件随工作流保存/重载恢复（兼容 `widgets_values` 尾部成对值与 `widgets_values_named`）。

## 输出

| 输出 | 类型 | 说明 |
|---|---|---|
| `MODEL` | `MODEL` | 从 `pipe.base_model` 应用最终保留行后的模型（抽中行=随机强度；其余行=管道基线强度）。仅模型侧；CLIP 未改动。 |
| `LORA_PIPE` | `ED_LORA_PIPE` | 新管道：`base_model`/`base_clip` 保留原值；`stack` 按原顺序包含保留行的最终强度（抽中行=随机值，其他行=基线，clip=0）；`remove_unselected_loras=true` 时只含抽中行 + 固定排除行。若输入管道带 `ed_locks`，会继续携带。可接 `Context Big.lora_pipe`、`Save Image 🔔ED.lora_pipe` 或 `XY Input: LoRA Sweep 💬ED`。 |
| `INFO` | `STRING` | 报告：`Seed`（fixed/fresh）、`Strength Rounding`、`Baseline Strength Source (other LoRAs)`、`Normalizer Exclude Filter` / `Normalizer Exclude Source`、候选与过滤后数量、`Selected (strength overridden by random)`、`Preserved Other LoRAs`、`Fixed Excluded LoRAs`、`Removed LoRAs`（删除模式）与 warning。 |
| `SEED` | `STRING` | 本次运行实际使用的 seed 文本（`random_seed=0` 时就是运行时随机得到的整数转成的字符串；填回 `random_seed` 可复现）。可直接接 **Save Image 🔔ED.used_seed**、`ShowText` 或文件名拼接（无需 Any to String）。 |
| `SELECTED` | `STRING` | 抽中的 LoRA 与强度，`name: strength` 每行一条；无抽中时为空字符串。`apply_normalizer=false` 时为随机采样后按 `rounding` 舍入的强度；`apply_normalizer=true`（normalize 模式）时为经过 Normalizer 映射后的**最终应用强度**（与 `MODEL` 一致）；blend 模式仍显示采样值。可直接接 **Save Image 🔔ED.selected_loras**。 |

## apply_normalizer（与 XY Sweep 同语义）

- 参数位置在 `lora_pipe` 后；`true` 时参数栏高亮黄色（与 `XY Input: LoRA Sweep / LoRA Plot` 的 `apply_normalizer` 相同绘制）。
- **直接接 Power Loader**（`Power Lora Loader → Selector`）：Selector 从执行 prompt 读取工作流中 `LoRA Weight Normalizer ED` 的 `mode / target_weight / min_strength_map / rounding_normalize / rounding_exclude / 排除行(含倍率)`，按 XY Sweep 的方式对随机覆盖后的栈生成并应用 Normalizer 计划：
  - 排除行（`use_normalizer_excludes=true` 时不参与随机）最终 = 源强度 × 行倍率（含 `rounding_exclude` 舍入）；
  - 参与归一化的行（含被随机抽中的行）按 `min_strength_map`（优先）或 `target_weight` 缩放并舍入；
  - 输出 `MODEL` / `LORA_PIPE` 为该计划的结果，`LORA_PIPE.ed_locks` 记录新的排除锁定；`SELECTED` 显示最终应用强度；INFO 末尾追加 `--- apply_normalizer=True (LoRA Weight Normalizer mapping) ---` 与完整 Normalizer 报告。
- **线性 Normalizer 上游**（`Normalizer → Selector`，输入管道带 `ed_locks`）：随机覆盖后再次按 Normalizer 配置映射——用 `ed_locks.source_strengths`（归一化前原强度）重建随机后的栈：未抽中行=原强度、抽中行=随机强度、被锁定的排除行=管道中已应用的锁定强度（**不再乘倍率**），再按 `min_strength_map`（优先）/ `target_weight` / `rounding_normalize` 映射一次。例：40 行源强度 0.2~1.0、`min_strength_map=0.05`（上游 factor 0.25 → 管道 0.05~0.25），随机抽中两行 1.0 / 0.6 → 输出映射为 **0.25 / 0.15**，其余行 0.05/0.10/0.15/0.20，排除行保持 1.0；不会因为管道最小强度已等于 0.05 而出现 factor=1.0、随机值原样落下。`blend` 模式同样按排除行 + 合并体的规则处理（参与行合并为一个 LoRA 以 `applied_target_weight` 应用，`LORA_PIPE` 仅保留固定排除行）。
  > 旧版 Normalizer 输出的管道若没有 `source_strengths`（升级前保存的图/管道对象），回退为按管道现有强度映射并打印 `source lock metadata unavailable` 提示。
  > `target_weight` 同样映射：当 `min_strength_map = 0`（关闭）时，按 `factor = target_weight / 重建栈的 included 总强度` 缩放（排除行仍按锁定强度不参与）；当 `min_strength_map > 0` 时它优先于 `target_weight`，`target_weight` 按设计被忽略。
- `use_normalizer_excludes` 与 `apply_normalizer` 相互独立：前者控制随机候选池是否排除 Normalizer 排除行，后者控制随机后是否套用 Normalizer 映射。
- 未找到 Normalizer 配置（prompt 中没有 `LoRA Weight Normalizer 💬ED`）：警告 `apply_normalizer=True but no LoRA Weight Normalizer ED node found in prompt; falling back to random-only behavior`，行为等同 `false`。

## 随机与基线语义

1. **基线**（默认所有保留行）：
   - 输入管道带 `ed_locks`（线性 Normalizer → Selector）：所有行基线 = 管道现有强度（Normalizer 已归一化 /
     已乘排除倍率）；固定排除行保持该强度。
   - 旧接线回退：下游 Normalizer → 其他行基线为 Power Loader 源强度；输出管道中的固定排除行也保留源强度
     （避免下游重复乘倍率），Selector 自身 `MODEL` 应用 `源强度 × 倍率`；同源并线 Normalizer → 基线为其有效
     强度（normalize 应用强度；blend 时仅排除行为倍率强度、其余为源强度）。
   - 无 Normalizer：全部行 = Power Loader 源强度。
2. **候选池**：上游管道全部行（按 `normalize_name` 去重）；`use_normalizer_excludes=true` 时减去 Normalizer 启用的排除行
   （旧接线为 prompt 中按关系识别到的 Normalizer；`exclude_lora_N_toggle=false` 不算排除）。
3. **抽取**：`random.Random(seed)` 无放回抽取 `min(lora_count, 候选数)` 个不同 LoRA；`seed=0` 重新取 31 位正整数。
4. **覆盖**：对第 i 个抽中行采样 `uniform(low, high)` 并按 `rounding` 舍入覆盖基线。
5. **保留与删除**：`remove_unselected_loras=false` 保留全部行；`true` 只保留抽中行 + 固定排除行（`fixed_excluded_keys`），
   其余行从 `MODEL` 与 `LORA_PIPE.stack` 删除并在 INFO 的 `Removed LoRAs` 列出。排除开关关闭的行不在固定集合中，
   未抽中时会被删除。
6. **应用**：按原栈顺序对 `base_model` 依次应用保留行；强度为 0 的行保留在栈中但不调用加载器。
7. **CLIP**：本节点只随机模型强度，不应用/不改动 CLIP；输出管道 clip 记为 0。

## 示例 INFO（线性 Normalizer → Selector）

```text
=== LoRA RANDOM SELECTOR ===
Seed: 1691891364 (fresh random; input seed=0)
Strength Rounding: 2位小数点
Baseline Strength Source (other LoRAs): LoRA Weight Normalizer #5 (normalized LORA_PIPE strengths)
Normalizer Exclude Filter: on (LoRA Weight Normalizer #5, pipe lock)
Normalizer Exclude Source: LORA_PIPE lock metadata (upstream Normalizer output)
Normalizer Excluded LoRAs: 1: Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors
Remove Unselected LoRAs: off (all unselected rows preserved)
Candidate LoRAs (Power Loader enabled): 6
Available Candidates: 5
Filtered By Normalizer Excludes: 1: Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors
Requested LoRAs: 2
Selected LoRAs: 2
Selected (strength overridden by random):
  [1] Moss\cinevivid_mossV1.safetensors: 0.76 (Model1S~Model1E 0.2~0.8)
  [2] Moss\3dcharacter-moss.safetensors: 0.41 (Model2S~Model2E 0.3~0.7)
Preserved Other LoRAs (not randomized): 3
  [kept] Moss\figz_style-Moss.safetensors: 1.200
  [kept] Moss\cinematic_fantasy_moss_v3.safetensors: 0.600
  [kept] Moss\realistic_v1.safetensors: 0.300
Fixed Excluded LoRAs (kept, not randomized): 1
  [fixed] Moss\moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors: 1.000 x 1.00 -> 1.000
```

（示例数值：Normalizer `target_weight=3.0` 时 0.8→1.2、0.4→0.6、0.2→0.3；抽中的 `cinevivid` 原 0.4 被覆盖为随机值，
`3dcharacter` 原 0.2 被覆盖为 0.41；被锁定的 4step 固定 1.0 不参与随机。实际抽中行按 seed 变化。）

启用 `apply_normalizer=true` 时，INFO 末尾会追加类似下面的映射段（直接接 Power Loader + `target_weight=5.0`、排除 figz 倍率 0.5 的示例）：

```text
--- apply_normalizer=True (LoRA Weight Normalizer mapping) ---
=== NORMALIZE MODE ===
Target Total Weight: 5.00
Normalization Factor: 7.1429
Applied LoRAs:
  [excluded] Moss\figz_style-Moss.safetensors: 0.800 x 0.50 -> 0.400
  Moss\cinevivid_mossV1.safetensors: 0.300 -> 2.143
  Moss\realistic_v1.safetensors: 0.400 -> 2.857
```

## 与 Save Image / Load Image 元数据配合

- `Selector.SEED (STRING)` → `Save Image 🔔ED.used_seed`
- `Selector.SELECTED (STRING)` → `Save Image 🔔ED.selected_loras`
- `Selector.LORA_PIPE`（或 `Normalizer.LORA_PIPE`）→ `Save Image 🔔ED.lora_pipe`（写 `ed_all_loras`）
- `Selector.INFO` / `Normalizer.INFO` → `Save Image 🔔ED.info`（写 `ed_lora_info`）

保存后可用 **Load Image 💬ED**（打开/上传图片）读回 `SEED` / `SELECTED_LORAS` / `ALL_LORAS` / `INFO`。详见
[`IMAGE_LORA_METADATA_ED.md`](IMAGE_LORA_METADATA_ED.md)。

## 控制台日志

```text
[ED-CORE] LoRA Weight Normalizer emitted LORA_PIPE rows=6 locked_excluded=1 pipe_fingerprint=...
[ED-CORE] LoRA Weight Normalizer mode=normalize target=3.00 ... applied_total=3.0000 excluded_final=1.0000 ...
[ED-CORE] LoRA Random Selector normalizer_excludes=True pipe_lock=True locked_normalizer=#5 excluded=[...]
[ED-CORE] LoRA Random Selector seed=1691891364 requested=2 candidates=5 filtered_by_normalizer=1 preserved_other=3 fixed_excluded=1 removed=0 remove_unselected=False baseline=LoRA Weight Normalizer #5 (normalized LORA_PIPE strengths) normalizer_excludes=True pipe_lock=True rounding=2位小数点 pipe=...
[ED-CORE] LoRA Random Selector applied seed=1691891364 selected=[...] strengths=[...] preserved_other=3 fixed=[...] removed=[] kept_stack=6 pipe_fingerprint=...
```

## 与 XY Sweep 的搭配

- 通常保持 `XY Input: LoRA Sweep 💬ED` 直接接 `Power Lora Loader ED.LORA_PIPE`；本节点不参与 `apply_normalizer` 开关逻辑。
- 把 `Selector.LORA_PIPE` 接到 Sweep 时可对随机后的最终栈扫描，但需自行确认目标/范围符合预期。
- 随机覆盖在 `Normalizer` 之后执行：选中行的随机强度会覆盖归一化后的值，未被选中的行仍保持 Normalizer 后的强度。

## 边界与兼容

- `lora_pipe` 不是 `ED_LORA_PIPE` 或 `base_model` 为空：抛出带中文说明的 `ValueError`。
- 管道为空、全部候选被排除、`lora_count=0`：不覆盖任何强度；默认所有行按基线保留；删除模式只保留固定排除行
  （无固定排除行则输出空栈）；INFO 给出 warning。
- `lora_count` 超过候选数：覆盖全部候选，其余行按保留/删除模式处理；INFO warning 标注 `requested N ... randomizing M`。
- 范围端点超过 `-10~10` 会夹取；非法/缺失回退默认 `0.2 / 1.0`；`Model{i}S > Model{i}E` 自动交换。
- 旧存档缺少 `model_{i}_s/e` 使用默认范围；`widgets_values_named` 优先按名称恢复。

## 测试

```powershell
I:\ComfyUI\python\python.exe -m unittest tests.test_lora_random_selector_ed tests.test_lora_weight_normalizer_ed tests.test_lora_metadata_ed -v
```

`tests/test_lora_random_selector_ed.py` 覆盖：舍入别名/半进位、范围解析与夹取/交换、固定与随机 seed、独占抽样与栈顺序、
槽位范围映射、线性管道锁（排除行不随机且保持管道归一化强度；关闭过滤时全部可随机；删除模式保留锁定行）、旧接线
回退（下游 Normalizer 保留源强度、同源并线基线）、`SEED` / `SELECTED` 输出、保留删除语义与 INFO 文本、
节点契约与集成调用。
