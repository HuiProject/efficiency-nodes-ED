# LoRA Weight Normalizer ED（MODEL / INFO / LORA_PIPE）

`LoRA Weight Normalizer 💬ED` 复刻 StarNodes 的 `⭐ Star Dynamic LoRA Weight`
（normalize / blend），但**不需要在节点里手动填写 LoRA 与强度**：它直接读取
`Power Lora Loader 💬ED (LORA_STACK).LORA_PIPE` 的启用堆栈、基础模型与强度
（与 `XY Input: LoRA Sweep 💬ED` 相同的数据来源）。

## 接线

```text
UNETLoader ──> Power Lora Loader ED.model
Power Lora Loader ED.LORA_PIPE ──> LoRA Weight Normalizer ED.lora_pipe
LoRA Weight Normalizer ED.LORA_PIPE ──> LoRA Random Selector ED.lora_pipe（推荐线性链：先归一化，再随机覆盖）
                                       └─ 或 Context Big ED.lora_pipe / XY Input: LoRA Sweep ED（读取最终有效栈）
LoRA Weight Normalizer ED.MODEL ──> Context Big ED.model（或 If/Else 开关的 on_true）
```

`Power Lora Loader ED` 仍按原方式输出 `CONTEXT` / `LORA_PIPE`；归一化节点从
`lora_pipe.base_model` 重新应用堆栈，因此启用开关为 true 时 `Context Big` 的
`model` 被归一化结果覆盖（与 Star 节点的用法一致）。XY LoRA Sweep 仍依赖
Power Loader 的 `LORA_PIPE`，不要移除 Power Loader。

## 输入 / 输出

| 输入 | 说明 |
|---|---|
| `lora_pipe` | `ED_LORA_PIPE`，来自 `Power Lora Loader 💬ED`（也必须连接它的 `model` 输入） |
| `mode` | `normalize`（缩放强度使未排除行总权重 = `target_weight`）或 `blend`（把未排除行按相对权重平均合并成一个 LoRA，再以 `target_weight` 应用） |
| `min_strength_map` | **LoRA 最低值映射**（位于 `target_weight` 上方）：默认 `0` 表示关闭；`>0` 时把 **Normalize 的 LoRA** 中最小的原强度映射到该值，其余按 `最低值 × (原强度 / 最小原强度)` 等比映射。例：最低值 `0.05`、堆栈里最小原强度 `0.2` → `0.200 -> 0.05`；`0.400` 是它的 2 倍 → `0.05 × (0.4/0.2) = 0.1`。**开启后优先级高于 `target_weight`**（不再按 target_weight 归一化，target 设置被忽略）；只影响 Normalize 的 LoRA，不影响排除行，也不改变 `blend` 的合并比例。 |
| `target_weight` | 0–10，默认 1.0；当 `min_strength_map > 0` 且 mode=normalize 时不参与缩放 |
| `rounding_normalize` | Normalize 的 LoRA 强度四舍五入（在 `target_weight` 下方）：`关闭`（默认，全精度）/ `保留1位小数点` / `保留2位小数点`。作用于未排除行归一化后的应用强度（blend 模式作用于合并体的 `target_weight`），十进制半进位；开启后应用总权重会在 `target_weight` 附近浮动。例（factor 0.64）：`0.200 -> 0.128` 保留2位=`0.13`、保留1位=`0.1`；`0.400 -> 0.256` 保留2位=`0.26`、保留1位=`0.3`。不影响排除行。 |
| `rounding_exclude` | 排除的 LoRA 最终值四舍五入（位于 `rounding_normalize` 下方）：`关闭`（默认，全精度）/ `保留1位小数点` / `保留2位小数点`。作用于排除行最终强度 = Power Loader 原强度 × 该行倍率（如 `0.800×0.33=0.264` → 保留2位=`0.26`、保留1位=`0.3`）。与 `rounding_normalize` 相互独立，可任意组合。 |
| `exclude_count` | 排除行数量（0–50）；前端 `＋ 排除 LoRA` / `－ 排除 LoRA` 按钮与数字控件均可调整 |
| `exclude_lora_1..N` | 前端动态行（node-owned 合并条：左侧开关 + 中间 LoRA 名 + 右侧 `◀ 1.00 ▶` 强度倍率，候选 = 所连 Power Loader 的全部行含已关闭行）；保存于 `widgets_values` |
| `exclude_lora_1..N_toggle` | 每行的隐藏布尔开关（随行序列化）；`false` 时该行保留但不参与排除，等价于取消勾选而不删行；缺省按 `true` 兼容旧存档 |
| `exclude_lora_1..N_strength` | 每行的隐藏数值倍率（默认 `1.0`，范围 0–10，2 位小数；点击行右侧 `◀`/`▶` 每次 ±0.05，点中间数值弹出输入框）。与 Power Loader 里该 LoRA 的模型强度相乘得到最终强度：原 0.8 × 0.5 = **0.4**；设为 0 即不应用该 LoRA。仅排除行生效，不参与归一化求和。 |

| 输出 | 说明 |
|---|---|
| `MODEL` | 归一化/合并后的模型 |
| `INFO` | 与 Star 节点同风格的应用明细文本（含缩放系数、排除行、逐行前后强度） |
| `LORA_PIPE` | `ED_LORA_PIPE`，携带最终有效强度与锁定信息（`ed_locks`：`excluded_keys` / `excluded_names` / `excluded_strengths` / `source_node` / `mode` / `source_strengths`，`source_strengths` 为进入 Normalizer 之前的每行原强度）。`normalize` 模式：全部行按原顺序输出 `(name, applied, clip)`（参与行=归一化 / 最低值映射 / 舍入后的强度；排除行=`原强度 × 倍率` 舍入后的强度）；`blend` 模式：参与行已合并进 `MODEL`，管道只携带固定的排除行（`applied` 强度）。下游 `LoRA Random Selector ED` 用锁定信息保证排除行不参与随机并固定保留；开启 `apply_normalizer` 时用 `source_strengths` 重建“归一化前的源栈 + 随机覆盖”再映射（避免对已映射强度二次计算导致 `min_strength_map` factor 恒为 1.0）。下游其它消费方（Context Big / XY Sweep / Save Image）可直接读取最终栈强度。 |

## 排除（exclude）语义

`XY Input: LoRA Sweep ED` 的候选与名称比较同样来自所连 Power Loader 的堆栈。
排除行**不参与归一化求和**，但仍**单独应用**，最终强度 = Power Loader 原模型强度 ×
该行右侧倍率（默认 1.0）。典型用例：`moss_sft_4step_chk60000_rank_64_lora_comfyui.safetensors`
（4 步加速 LoRA）排除并保持 1.0（或倍率调到 0.5 → 0.5），其余风格 LoRA 归一到 `target_weight`：

```text
=== NORMALIZE MODE ===
Total LoRAs: 36              # 堆栈里启用的 LoRA 总数
Normalizing LoRAs: 35        # 当前参与归一化的 LoRA 数
Excluded LoRAs: 1            # 被排除的 LoRA 数
Target Total Weight: 8.00
Original Total (included): 10.6000     # 不含被排除的 1.000
Normalization Factor: 0.7547           # target 8.0 / 10.6000
Strength Rounding (Normalizing LoRAs): 关闭
Strength Rounding (Excluded LoRAs): 关闭
Applied Total (included): 8.0000
Excluded (applied separately, final = Power Loader strength x multiplier):
  Moss\moss_sft_4step_...: 1.000 x 0.50 -> 0.500
Excluded Final Total: 0.500
Applied LoRAs:
  [excluded] Moss\moss_sft_4step_...: 1.000 x 0.50 -> 0.500
  Moss\figz_style-Moss.safetensors: 1.000 -> 0.755
```

- 名称比较用 `normalize_name`（`/` 与 `\` 等价、大小写无关）；重复选择只算一次（取首个有效行的倍率）。
- 每行左侧的药丸开关=该行是否生效（关掉时行保留、LoRA 仍参与归一化，只是不排除）；点击 LoRA 名弹出候选菜单（同 Sweep 行）；右侧 `◀ 1.00 ▶` 为强度倍率（点箭头 ±0.05，点数值弹出输入框，0–10，默认 1.0），与 Power Loader 原强度相乘：0.8 × 0.5 → 最终 0.4。
- `rounding_normalize` 与 `rounding_exclude` 两套参数各 3 档、互相独立：归一化行舍入 2 位而排除行不舍入（`0.264`），或排除行舍入 2 位（`0.26`）而归一化行保持全精度，均可自由组合。INFO 的 `Strength Rounding (Normalizing LoRAs)` / `Strength Rounding (Excluded LoRAs)` 两行分别显示当前档位，排除行显示舍入后的最终强度，`Excluded Final Total` 随之变化。
- 兼容旧版单一 `rounding`：加载旧工作流时自动映射为两参数 —— 旧「保留N位小数点」→ 只设 `rounding_normalize`；旧「保留N位小数点（含排除）」→ 两者都设 N 位；「关闭」→ 两者关闭。
- 未知/过期名称只会打印 `unknown exclude rows ignored`，不会中断执行。
- `blend` 模式下：排除行先按「原强度 × 倍率」应用，未排除行按 `abs(strength)/sum(abs)`
  加权合并后以 `target_weight` 应用（与 Star 的 blend 张量级合并一致）。
- 模型侧只应用 MODEL（与 Star 节点一致，不返回 CLIP）。

## 最低值映射（min_strength_map）

`min_strength_map` 默认 `0`（关闭，走原来的 `target_weight / included_total` 归一化）。
设为大于 0 的值（例如 `0.05`）后，在 `normalize` 模式下：

1. 取参与 Normalize 的 LoRA（不含排除行）中**最小的原强度** `min_source`；
2. 缩放系数 `factor = min_strength_map / min_source`；
3. 每行应用强度 = `round(source × factor)`（再按 `rounding_normalize` 舍入）。

例：`min_strength_map=0.05`，最小原强度 `0.2` → `factor=0.25`：

```text
Total LoRAs: 2
Normalizing LoRAs: 2
Excluded LoRAs: 0
Min Strength Mapping: 0.05 (priority before Target Total Weight; target_weight ignored)
Target Total Weight: 6.00
Original Total (included): 0.6000
Mapped Minimum Source Strength: 0.2000
Minimum Map Factor: 0.2500
Strength Rounding (Normalizing LoRAs): 关闭
Strength Rounding (Excluded LoRAs): 关闭
Applied Total (min-mapped): 0.1500
Applied LoRAs:
  Moss\cinevivid_mossV1.safetensors: 0.200 -> 0.050
  Moss\cinematic_fantasy_moss_v3.safetensors: 0.400 -> 0.100
```

- 该参数**优先级高于 `target_weight`**：开启后 target 不再参与计算（不同 target 得到完全相同的应用强度，总权重随堆栈比例自然浮动）。
- **只影响 Normalize 的 LoRA**：排除行仍按 `原强度 × 该行倍率` 单独应用；`blend` 模式忽略该参数（合并权重只看相对比例）。
- 与 `rounding_normalize` 可叠加：映射后的强度再按 1/2 位小数四舍五入。
- `min_strength_map` 参数条在 `0` 时保持默认配色，非 `0` 时前端高亮为黄色（只改绘制，不影响取值、点击/输入、序列化与 prompt）。
- 若 Normalize 的 LoRA 全为 0 强度或无参与行，则映射不激活并在 INFO 给出 warning。

## 与 XY LoRA Sweep / XY Plot 的关系

- **正常出图（XY 节点未启用/已禁用）**：`Power Loader → Normalizer → If/Else → Context Big.model → KSampler`，归一化后的模型（含 `target_weight` / `min_strength_map` / rounding / 排除行倍率）生效。若还要随机覆盖强度，线性接 `Normalizer.LORA_PIPE → LoRA Random Selector.lora_pipe`，把 `Selector.MODEL` 接到 `Context Big.model`（见 `LORA_RANDOM_SELECTOR_ED.md`）。
- `XY Input: LoRA Sweep 💬ED` 与 `XY Input: LoRA Plot` 的 `batch_count` 前新增布尔开关 **`apply_normalizer`**（默认 `false`，为 `true` 时该布尔 bar 高亮为黄色）：
  - **`false`（默认）**：保持原 XY 行为 —— `sample_lora_sweep_v2` / `sample_lora_xy_grid_v2` 从 Sweep/Plot 的 `lora_pipe` 取 `base_model` 与原始 `stack`，扫描目标用扫描强度（first→last），其他 LoRA 用 Power Loader 原强度；Normalizer 节点不参与。
  - **`true`**：每个 XY 单元格先得到被扫描强度覆盖后的完整栈，再按工作流中 `LoRA Weight Normalizer ED` 的设置（`mode` / `min_strength_map` / `target_weight` / `rounding_normalize` / `rounding_exclude` / `exclude_count` 及排除行开关+倍率）生成计划并应用：
    - **排除行**：最终强度 = 扫描强度 × 该行倍率。例：`figz_style` 倍率 `0.5`，扫描 `0.2~0.8` → `0.2×0.5=0.1`、`0.8×0.5=0.4`。
    - **Normalize 行**：按该单元格栈计算 `min_strength_map` / `target_weight`（与 `rounding_normalize`）后的强度。例：映射系数 `0.2/0.4=0.5`，扫描 `0.4~0.6` → `0.4×0.5=0.2`、`0.6×0.5=0.3`。
    - `XY Input: LoRA Plot`（旧叠加节点）在 `apply_normalizer=true` 时不再叠加在已应用的 `context.model` 上，而是和 Sweep 一样从原始 `pipe.base_model` 全栈重建后再套用 Normalizer；混合 X/Y 轴同样先合并覆盖再映射。`blend` 模式按 Normalizer 的「排除行按倍率 + 未排除行合并后按 target」执行。
  - 配置自动取自执行 prompt 里激活的 `LoRA Weight Normalizer 💬ED` 节点（唯一时直接使用；多个时取节点编号最大的一个并打印提示；找不到则按原样运行并在日志 `[XY-ED-NORM]` 提示回退）。日志会打印每个单元格的 `[XY-ED-NORM] ... effective stack:` 最终强度。

## 边界日志

```text
[ED-CORE] LoRA Weight Normalizer mode=normalize target=3.00 pipe=<fp> stack=36 included=35 excluded=1 factor=0.2927 exclude_rows=1
[ED-UI] Normalizer exclude row created { node, index, lora }
[ED-UI] Normalizer count changed { node, count }
```

## 测试

```powershell
$env:PYTHONPATH = "I:\ComfyUI\ComfyUI"
I:\ComfyUI\python\python.exe -m unittest test_lora_weight_normalizer_ed -v   # 在 efficiency-nodes-ED 目录运行
```
