"""ED LoRA Weight Normalizer — pure planning helpers.

Replicates the StarNodes ``Star Dynamic LoRA Weight`` math (``normalize`` /
``blend``) for a stack that already lives in an ED ``Power Lora Loader 💬ED``
pipe, so a workflow never has to duplicate LoRA rows or strengths into the
normalizer node.

Node-owned parameters: ``mode`` (``normalize`` / ``blend``),
``min_strength_map`` (0 = off; >0 maps the smallest included source strength
proportionally and takes priority over ``target_weight``), ``target_weight``,
``rounding_normalize`` / ``rounding_exclude`` (independent 1/2-decimal
half-up rounding), and ``exclude_count`` with dynamic exclude rows.  Excluded
rows stay OUTSIDE the normalized total and are applied separately at
``Power Loader strength x exclude_lora_N_strength`` (row multiplier default
1.0; for example a 4-step accelerator can stay at 1.00 while the style stack
is normalized).  ``mode="blend"`` merges the included rows by relative
strength and applies the blended LoRA at ``target_weight``.

The same planning helpers are also used by ``LoRA Weight Normalizer ED`` and by
the XY Sweep/Plot ``apply_normalizer`` switch to map each grid cell.

This module performs no model loading; it turns a pipe stack plus the
exclude rows into a deterministic apply plan the node executes and the tests
assert on.
"""

from __future__ import annotations

import math
from decimal import Decimal, ROUND_HALF_UP

try:
    from .xy_lora_ed import normalize_name
except ImportError:
    from xy_lora_ed import normalize_name

MAX_EXCLUDE_LORAS = 50
VALID_MODES = ("normalize", "blend")
ROUNDING_OPTIONS = ("关闭", "保留1位小数点", "保留2位小数点")
DEFAULT_EXCLUDE_STRENGTH = 1.0
EXCLUDE_STRENGTH_MIN = 0.0
EXCLUDE_STRENGTH_MAX = 10.0
DEFAULT_MIN_STRENGTH_MAP = 0.0
MIN_STRENGTH_MAP_MAX = 10.0
NORMALIZER_CLASS_TYPE = "LoRA Weight Normalizer 💬ED"
_ROUNDING_ALIASES = {
    "关闭": None, "off": None, "none": None, "disabled": None, "0": None, "": None,
    "保留1位小数点": 1, "保留1位小数": 1, "1位": 1, "1位小数": 1, "1": 1,
    "round1": 1, "round_1": 1,
    "保留2位小数点": 2, "保留2位小数": 2, "2位": 2, "2位小数": 2, "2": 2,
    "round2": 2, "round_2": 2,
    # 兼容旧版单一 rounding 的「（含排除）」值：单参数解析时只取位数。
    "保留1位小数点（含排除）": 1, "保留1位小数点(含排除)": 1,
    "保留2位小数点（含排除）": 2, "保留2位小数点(含排除)": 2,
}
# 旧版单一 rounding 选项 → 拆分后的 (rounding_normalize, rounding_exclude)。
_LEGACY_ROUNDING_PAIRS = {
    "关闭": ("关闭", "关闭"),
    "保留1位小数点": ("保留1位小数点", "关闭"),
    "保留2位小数点": ("保留2位小数点", "关闭"),
    "保留1位小数点（含排除）": ("保留1位小数点", "保留1位小数点"),
    "保留2位小数点（含排除）": ("保留2位小数点", "保留2位小数点"),
}
_EPS = 1e-9


# <0> 强度四舍五入选项（两套参数共用）：关闭 / 1 位小数 / 2 位小数（十进制半进位）。
def resolve_rounding(value):
    """Return ``(digits_or_None, canonical_label)`` for a rounding choice."""
    raw = str(value if value is not None else "关闭").strip()
    if raw not in _ROUNDING_ALIASES:
        raise ValueError(f"rounding 必须是 {ROUNDING_OPTIONS} 之一，收到 {value!r}")
    digits = _ROUNDING_ALIASES[raw]
    label = "关闭" if digits is None else f"保留{digits}位小数点"
    return digits, label


def legacy_rounding_pair(value):
    """Map a pre-split single rounding value to ``(normalize, exclude)`` labels.

    Used when loading older workflows/prompts that only had ``rounding``:
    关闭 -> both off, 保留N位 -> normalize only, 保留N位（含排除） -> both N digits.
    """
    raw = str(value if value is not None else "关闭").strip()
    normalized = raw.replace("(", "（").replace(")", "）")
    if normalized in _LEGACY_ROUNDING_PAIRS:
        return _LEGACY_ROUNDING_PAIRS[normalized]
    _, label = resolve_rounding(raw)
    return label, "关闭"


def round_strength(value, digits):
    """Round a strength to ``digits`` decimals with half-up (四舍五入)."""
    number = float(value)
    if digits is None:
        return number
    digits = int(digits)
    quantum = Decimal(1).scaleb(-digits)
    return float(Decimal(str(number)).quantize(quantum, rounding=ROUND_HALF_UP))


# <0b> 排除行强度倍率：与 Power Loader 里的原模型强度相乘（默认 1.0）。
def resolve_exclude_strength(value, default=DEFAULT_EXCLUDE_STRENGTH):
    """Return a clamped per-row strength multiplier (0–10, default 1.0)."""
    if value in (None, ""):
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return max(EXCLUDE_STRENGTH_MIN, min(EXCLUDE_STRENGTH_MAX, number))


# <0c> LoRA 最低值映射：0=关闭；>0 时把 normalize 堆栈里最小的原强度映射到该值，
# 其余行按比例 min_value × (原强度 / 最小原强度) 映射（如 0.2→0.05、0.4→0.1）。
# 开启后优先级高于 target_weight（不再按 target_weight 归一化），且只影响 normalize 的 LoRA。
def resolve_min_strength_map(value, default=DEFAULT_MIN_STRENGTH_MAP):
    """Return a clamped min-strength mapping value (0 = disabled, max 10)."""
    if value in (None, ""):
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return max(0.0, min(MIN_STRENGTH_MAP_MAX, number))


# <1> 只读取 exclude_count 以内的排除行；"None"/空值/关闭开关的行不进入计划。
def parse_exclude_rows(exclude_count, row_values, max_rows=MAX_EXCLUDE_LORAS):
    """Return ``(clamped_count, [(row_index, name, strength_multiplier), ...])``
    for active rows.

    Each row has a Power Loader-style enable toggle ``exclude_lora_{i}_toggle``
    (default ``True`` so legacy rows without the toggle keep working) and a
    strength multiplier ``exclude_lora_{i}_strength`` (default ``1.0``) that is
    multiplied with the LoRA's Power Loader model strength when applied.
    A row whose toggle is off stays in the workflow but does not exclude its
    LoRA.
    """
    try:
        count = int(exclude_count or 0)
    except (TypeError, ValueError):
        count = 0
    count = max(0, min(count, int(max_rows)))
    rows = []
    row_values = row_values or {}
    off_values = (False, 0, "false", "False", "0", "off", "OFF")
    for index in range(1, count + 1):
        name = row_values.get(f"exclude_lora_{index}")
        if name in (None, "", "None"):
            continue
        enabled = row_values.get(f"exclude_lora_{index}_toggle", True)
        if enabled in off_values:
            continue
        strength = resolve_exclude_strength(
            row_values.get(f"exclude_lora_{index}_strength", DEFAULT_EXCLUDE_STRENGTH)
        )
        rows.append((index, str(name), strength))
    return count, rows


# <2> 把排除行映射为规范化的栈键（Windows 路径大小写无关，去重）。
def _canonical_lora_names(available_loras=None, stack=None):
    canonical = {}
    for item in stack or []:
        canonical.setdefault(normalize_name(item[0]), str(item[0]))
    for name in available_loras or []:
        canonical.setdefault(normalize_name(name), str(name))
    return canonical


def resolve_exclude_plan(rows, available_loras=None, stack=None):
    """Map exclude rows onto canonical stack names with their multipliers.

    ``rows`` are ``(index, name, multiplier)`` tuples (``(index, name)`` is
    accepted for older callers).  Returns
    ``(matched_keys, matched_names, multipliers_by_key, unknown_names)``.
    Duplicate rows for one LoRA keep the first active row's multiplier.
    Unknown / stale names are reported but never raise.
    """
    canonical = _canonical_lora_names(available_loras, stack)
    matched_keys, matched_names, unknown = [], [], []
    multipliers = {}
    for row in rows or []:
        if len(row) >= 3:
            requested, multiplier = row[1], row[2]
        else:
            requested, multiplier = row[1], DEFAULT_EXCLUDE_STRENGTH
        key = normalize_name(requested)
        if key in canonical:
            if key not in multipliers:
                matched_keys.append(key)
                matched_names.append(canonical[key])
                multipliers[key] = resolve_exclude_strength(multiplier)
        else:
            unknown.append(str(requested))
    return matched_keys, matched_names, multipliers, unknown


def resolve_exclusions(row_names, available_loras=None, stack=None):
    """Map exclude names onto canonical stack names (multipliers ignored).

    Returns ``(matched_keys, matched_names, unknown_names)`` where keys use
    ``normalize_name`` so stack filtering is deterministic on Windows.
    Unknown / stale names are reported but never raise.
    """
    rows = [(index + 1, name, DEFAULT_EXCLUDE_STRENGTH)
            for index, name in enumerate(row_names or [])]
    keys, names, _, unknown = resolve_exclude_plan(rows, available_loras, stack)
    return keys, names, unknown


# <3> 构建可复现的应用计划：normalize 按比例缩放、排除行按「原强度 × 每行倍率」
# 单独应用；blend 把非排除行按绝对值权重平均成一个 LoRA 再以 target_weight 应用。
# rounding_normalize 对归一化行（blend 为合并体总强度）做 1/2 位四舍五入；
# rounding_exclude 对排除行最终值（原强度 × 倍率）做 1/2 位四舍五入；关闭则不改。
def build_normalizer_plan(stack, mode="normalize", target_weight=1.0,
                          excluded_keys=(), rounding_normalize="关闭",
                          rounding_exclude="关闭", excluded_multipliers=None,
                          min_strength_map=0.0):
    """Build the deterministic apply plan for an enabled pipe stack.

    ``stack`` rows are ``(name, model_strength, clip_strength)`` in Power
    Loader order; ``excluded_keys`` are ``normalize_name`` keys;
    ``rounding_normalize`` rounds included rows (and the blend merged strength);
    ``rounding_exclude`` rounds excluded rows' final ``source x multiplier``;
    both accept ``ROUNDING_OPTIONS`` (关闭 keeps full precision).
    ``excluded_multipliers`` maps excluded keys to a per-row multiplier
    (default 1.0) multiplied with the stack model strength, e.g. 0.8 x 0.5=0.4.
    ``min_strength_map`` (default 0 = off) maps the smallest included source
    strength to that value and scales every included row proportionally
    (``min_value x source / min_source``, e.g. 0.2->0.05 and 0.4->0.1).  When
    active in normalize mode it takes priority over ``target_weight`` (target
    is not used for scaling); excluded rows and blend mode are unaffected.

    Plan keys:
      mode, target_weight, original_total, factor
      min_strength_map, min_strength_map_active, min_source_strength
      normalization_basis  "min_strength_map" or "target_weight"
      rounding_normalize / rounding_normalize_digits
      rounding_exclude / rounding_exclude_digits
      items            stack order dicts:
                       {name, key, source, clip, excluded, multiplier, applied}
      blend_rows       [(name, blend_weight)] for included rows (blend mode)
      applied_target_weight  blend strength after normalize-side rounding
      applied_total    sum(abs(applied)) over included rows (after rounding)
      excluded_final_total   sum(abs(applied)) over excluded rows
      included_names / excluded_names / warnings
    """
    resolved_mode = str(mode or "normalize").strip().lower()
    if resolved_mode not in VALID_MODES:
        raise ValueError(f"mode 必须是 {VALID_MODES} 之一，收到 {mode!r}")
    normalize_digits, normalize_label = resolve_rounding(rounding_normalize)
    exclude_digits, exclude_label = resolve_rounding(rounding_exclude)
    min_map = resolve_min_strength_map(min_strength_map)
    try:
        target = float(target_weight if target_weight is not None else 1.0)
    except (TypeError, ValueError):
        target = 1.0
    target = max(0.0, target)

    excluded = {str(key) for key in (excluded_keys or ())}
    multipliers = {
        str(key): resolve_exclude_strength(value)
        for key, value in (excluded_multipliers or {}).items()
    }
    items = []
    for row in stack or []:
        name, model_strength, clip_strength = row
        key = normalize_name(name)
        is_excluded = key in excluded
        multiplier = multipliers.get(key, DEFAULT_EXCLUDE_STRENGTH) if is_excluded else None
        source = float(model_strength)
        if is_excluded:
            raw = source * multiplier
            if exclude_digits is not None:
                applied = round_strength(raw, exclude_digits)
            else:
                applied = round(raw, 10)
        else:
            applied = source
        items.append({
            "name": str(name),
            "key": key,
            "source": source,
            "clip": float(clip_strength),
            "excluded": is_excluded,
            "multiplier": multiplier,
            "applied": applied,
        })

    included = [row for row in items if not row["excluded"]]
    excluded_items = [row for row in items if row["excluded"]]
    included_total = sum(abs(row["source"]) for row in included)
    factor = 1.0
    min_map_active = False
    min_source_strength = None
    min_map_missing_source = False
    if resolved_mode == "normalize":
        if min_map > _EPS:
            positive_sources = [
                abs(row["source"]) for row in included if abs(row["source"]) > _EPS
            ]
            if positive_sources:
                min_source_strength = min(positive_sources)
                factor = min_map / min_source_strength
                min_map_active = True
                for row in included:
                    row["applied"] = round_strength(row["source"] * factor, normalize_digits)
            else:
                min_map_missing_source = True
                if included_total > _EPS:
                    factor = target / included_total
                    for row in included:
                        row["applied"] = round_strength(row["source"] * factor, normalize_digits)
        elif included_total > _EPS:
            factor = target / included_total
            for row in included:
                row["applied"] = round_strength(row["source"] * factor, normalize_digits)
    else:
        # blend：排除行按原强度×倍率保留，非排除行合并成一个 LoRA 以（可选舍入后的）target_weight 应用。
        # 最低值映射只影响 normalize 的 LoRA 强度，blend 的合并比例与目标强度不变。
        for row in included:
            row["applied"] = 0.0

    blend_rows = []
    if resolved_mode == "blend" and included:
        denom = included_total if included_total > _EPS else 1.0
        blend_rows = [(row["name"], abs(row["source"]) / denom) for row in included]
    applied_target_weight = round_strength(target, normalize_digits)
    applied_total = sum(abs(row["applied"]) for row in included)
    excluded_final_total = sum(abs(row["applied"]) for row in excluded_items)

    warnings = []
    if not items:
        warnings.append("Power Loader pipe stack is empty (all rows off?)")
    elif min_map_missing_source:
        warnings.append("min strength mapping ignored: included LoRAs have no positive strength")
    elif included and included_total <= _EPS:
        warnings.append("included LoRAs total strength is 0; normalize factor stays 1.0")
    if not included and items:
        warnings.append(
            "all LoRAs are excluded; normalizer only re-applies them separately "
            "(original strength x per-row multiplier)"
        )

    return {
        "mode": resolved_mode,
        "target_weight": target,
        "original_total": included_total,
        "factor": factor,
        "min_strength_map": min_map,
        "min_strength_map_active": min_map_active,
        "min_source_strength": min_source_strength,
        "normalization_basis": "min_strength_map" if min_map_active else "target_weight",
        "rounding_normalize": normalize_label,
        "rounding_normalize_digits": normalize_digits,
        "rounding_exclude": exclude_label,
        "rounding_exclude_digits": exclude_digits,
        "applied_target_weight": applied_target_weight,
        "applied_total": applied_total,
        "excluded_final_total": excluded_final_total,
        "total_count": len(items),
        "included_count": len(included),
        "excluded_count": len(excluded_items),
        "items": items,
        "blend_rows": blend_rows,
        "included_names": [row["name"] for row in included],
        "excluded_names": [row["name"] for row in excluded_items],
        "warnings": warnings,
    }


# <3b> XY Sweep / LoRA Plot 的 apply_normalizer 开关：从执行 prompt 里读取
# LoRA Weight Normalizer ED 节点的设置，并按每个单元格的栈生成映射计划。
def extract_normalizer_config(prompt, class_type=NORMALIZER_CLASS_TYPE, source_node=None):
    """Extract the active LoRA Weight Normalizer settings from a prompt dict.

    Returns ``None`` when no normalizer node is present (or when ``source_node``
    is supplied and that node is not a matching normalizer).  The returned dict
    is not yet bound to a stack; call :func:`bind_normalizer_config` with the
    pipe stack / available LoRAs to resolve the exclude rows.
    """
    if not isinstance(prompt, dict):
        return None
    matches = []
    for node_id, node in prompt.items():
        if not isinstance(node, dict):
            continue
        if str(node.get("class_type", "")) == str(class_type):
            matches.append((str(node_id), node.get("inputs") or {}))

    def _node_sort_key(item):
        try:
            return (1, int(item[0]))
        except (TypeError, ValueError):
            return (0, item[0])

    if source_node is not None:
        matches = [item for item in matches if str(item[0]) == str(source_node)]
        if not matches:
            return None
    matches.sort(key=_node_sort_key)
    if not matches:
        return None
    node_id, inputs = matches[-1]
    if len(matches) > 1:
        print(
            f"[ED-NORM-CFG] multiple {class_type} nodes in prompt: "
            f"{[item[0] for item in matches]}; using #{node_id}"
        )
    mode = str(inputs.get("mode", "normalize") or "normalize").strip().lower()
    if mode not in VALID_MODES:
        mode = "normalize"
    try:
        target_raw = inputs.get("target_weight", 1.0)
        target = float(1.0 if target_raw in (None, "") else target_raw)
    except (TypeError, ValueError):
        target = 1.0
    target = max(0.0, target)
    rounding_normalize = inputs.get("rounding_normalize")
    rounding_exclude = inputs.get("rounding_exclude")
    if rounding_normalize is None and rounding_exclude is None and inputs.get("rounding") is not None:
        try:
            rounding_normalize, rounding_exclude = legacy_rounding_pair(inputs.get("rounding"))
        except ValueError:
            rounding_normalize, rounding_exclude = "关闭", "关闭"
    rounding_normalize = str(rounding_normalize if rounding_normalize is not None else "关闭")
    rounding_exclude = str(rounding_exclude if rounding_exclude is not None else "关闭")
    count, rows = parse_exclude_rows(inputs.get("exclude_count", 0), inputs)
    return {
        "source_node": node_id,
        "mode": mode,
        "min_strength_map": resolve_min_strength_map(inputs.get("min_strength_map", 0.0)),
        "target_weight": target,
        "rounding_normalize": rounding_normalize,
        "rounding_exclude": rounding_exclude,
        "exclude_count": count,
        "exclude_rows": rows,
    }


def bind_normalizer_config(config, stack=None, available_loras=None):
    """Resolve exclude rows of a normalizer config against a pipe stack."""
    if not config:
        return None
    excluded_keys, excluded_names, multipliers, unknown = resolve_exclude_plan(
        config.get("exclude_rows") or [], available_loras, stack
    )
    bound = dict(config)
    bound["excluded_keys"] = excluded_keys
    bound["excluded_names"] = excluded_names
    bound["excluded_multipliers"] = multipliers
    bound["unknown_exclude_rows"] = unknown
    return bound


def build_cell_normalizer_plan(cell_stack, config):
    """Build a Normalizer apply plan for one XY cell stack."""
    config = config or {}
    return build_normalizer_plan(
        cell_stack,
        mode=config.get("mode", "normalize"),
        target_weight=config.get("target_weight", 1.0),
        excluded_keys=config.get("excluded_keys", ()),
        rounding_normalize=config.get("rounding_normalize", "关闭"),
        rounding_exclude=config.get("rounding_exclude", "关闭"),
        excluded_multipliers=config.get("excluded_multipliers") or {},
        min_strength_map=config.get("min_strength_map", 0.0),
    )


def normalized_cell_stack(cell_stack, plan):
    """Return a stack whose model strengths are the plan's applied values.

    Only valid for normalize mode: excluded rows get ``source x multiplier``,
    normalizing rows get their normalized (and optionally rounded) strengths;
    clip strengths are preserved from the input cell stack.  Returns ``None``
    for blend mode.
    """
    if not plan or plan.get("mode") != "normalize":
        return None
    effective = []
    for item, row in zip(plan["items"], cell_stack or []):
        effective.append((item["name"], float(item["applied"]), float(row[2])))
    return effective


def normalizer_pipe_stack(plan, stack):
    """Effective stack emitted by ``LoRA Weight Normalizer ED.LORA_PIPE``.

    Normalize mode keeps every input row in order at its applied model strength
    (included rows normalized / min-mapped / rounded; excluded rows
    ``source x multiplier`` rounded).  Blend mode merges included LoRAs into the
    single blended LoRA carried by MODEL, so its pipe only carries the fixed
    excluded rows at their applied strengths (included rows have no per-row
    strength and are not represented).
    """
    if not plan:
        return []
    rows = list(stack or [])
    result = []
    if plan.get("mode") == "normalize":
        for item, row in zip(plan.get("items", []), rows):
            clip = float(row[2]) if len(row) > 2 else 0.0
            result.append((str(item["name"]), float(item["applied"]), clip))
        return result
    by_key = {str(item.get("key")): item for item in plan.get("items", [])}
    for row in rows:
        name = str(row[0])
        item = by_key.get(normalize_name(name))
        if item is None or not item.get("excluded"):
            continue
        clip = float(row[2]) if len(row) > 2 else 0.0
        result.append((name, float(item["applied"]), clip))
    return result


def normalizer_pipe_locks(plan, source_node=None):
    """Lock metadata attached to the Normalizer's ``LORA_PIPE`` output.

    Downstream ``LoRA Random Selector ED`` reads this metadata to keep the
    Normalizer's active excluded rows out of the random candidate pool (when
    ``use_normalizer_excludes`` is on) and fixed at their applied strengths.

    ``source_strengths`` records every row's **pre-normalization** model
    strength (the value that entered the Normalizer).  When the Selector has
    ``apply_normalizer=True`` it rebuilds the Normalizer plan on
    ``source_strengths`` (with the selected rows overridden by random values)
    instead of on the already-mapped pipe strengths, so ``min_strength_map`` /
    ``target_weight`` are applied exactly once to the randomized stack.
    ``excluded_strengths`` keeps each excluded row's locked applied strength
    (source x multiplier, rounded) so it is not multiplied twice.
    """
    plan = plan or {}
    excluded_keys = []
    excluded_names = []
    excluded_strengths = {}
    source_strengths = {}
    for item in plan.get("items", []):
        key = str(item.get("key"))
        source_strengths[key] = float(item.get("source", 0.0))
        if not item.get("excluded"):
            continue
        excluded_keys.append(key)
        excluded_names.append(str(item.get("name")))
        excluded_strengths[key] = float(item.get("applied", 0.0))
    return {
        "source_node": None if source_node in (None, "") else str(source_node),
        "mode": plan.get("mode", "normalize"),
        "excluded_keys": excluded_keys,
        "excluded_names": excluded_names,
        "excluded_strengths": excluded_strengths,
        "source_strengths": source_strengths,
    }


# <4> 生成与 Star 节点同风格、并标注排除行与强度舍入的 INFO 文本。
def format_normalizer_report(plan, unknown_excludes=()):
    lines = []
    mode = plan["mode"]
    normalize_digits = plan.get("rounding_normalize_digits")
    exclude_digits = plan.get("rounding_exclude_digits")
    normalize_label = plan.get("rounding_normalize", "关闭")
    exclude_label = plan.get("rounding_exclude", "关闭")

    def applied_text(value, digits_value=normalize_digits):
        if digits_value is None:
            return f"{value:.3f}"
        return f"{value:.{digits_value}f}"

    def excluded_text(value):
        # 排除行按 rounding_exclude 档位显示（关闭=3 位小数，开启=1/2 位）。
        return applied_text(value, exclude_digits)

    # 计数摘要放在 Target ... 行上方：LoRA 总数 / 当前参与归一化数 / 排除数。
    total_count = plan.get("total_count", len(plan["items"]))
    included_count = plan.get("included_count", len(plan["included_names"]))
    excluded_count = plan.get("excluded_count", len(plan["excluded_names"]))

    if mode == "normalize":
        min_map_active = bool(plan.get("min_strength_map_active"))
        lines.append("=== NORMALIZE MODE ===")
        lines.append(f"Total LoRAs: {total_count}")
        lines.append(f"Normalizing LoRAs: {included_count}")
        lines.append(f"Excluded LoRAs: {excluded_count}")
        if min_map_active:
            lines.append(
                f"Min Strength Mapping: {plan.get('min_strength_map', 0.0):.2f} "
                f"(priority before Target Total Weight; target_weight ignored)"
            )
        lines.append(f"Target Total Weight: {plan['target_weight']:.2f}")
        lines.append(f"Original Total (included): {plan['original_total']:.4f}")
        if min_map_active:
            lines.append(
                f"Mapped Minimum Source Strength: {plan.get('min_source_strength') or 0.0:.4f}"
            )
            lines.append(f"Minimum Map Factor: {plan['factor']:.4f}")
        else:
            lines.append(f"Normalization Factor: {plan['factor']:.4f}")
        lines.append(f"Strength Rounding (Normalizing LoRAs): {normalize_label}")
        lines.append(f"Strength Rounding (Excluded LoRAs): {exclude_label}")
        if min_map_active:
            total_label = "Applied Total (min-mapped, rounded)" if normalize_digits is not None else "Applied Total (min-mapped)"
            lines.append(f"{total_label}: {plan['applied_total']:.4f}")
        elif normalize_digits is None:
            lines.append(f"Applied Total (included): {plan['applied_total']:.4f}")
        else:
            delta = plan["applied_total"] - plan["target_weight"]
            lines.append(
                f"Applied Total (rounded, target floats nearby): "
                f"{plan['applied_total']:.4f} (target {plan['target_weight']:.2f}, delta {delta:+.4f})"
            )
    else:
        lines.append("=== BLEND MODE ===")
        lines.append(f"Total LoRAs: {total_count}")
        lines.append(f"Normalizing LoRAs: {included_count}")
        lines.append(f"Excluded LoRAs: {excluded_count}")
        lines.append(f"Target Weight: {plan['target_weight']:.2f}")
        lines.append(f"Included LoRAs blended together: {len(plan['blend_rows'])}")
        lines.append(f"Strength Rounding (Normalizing LoRAs): {normalize_label}")
        lines.append(f"Strength Rounding (Excluded LoRAs): {exclude_label}")
    if plan["excluded_count"]:
        lines.append(
            "Excluded (applied separately, final = Power Loader strength x multiplier):"
        )
        for item in plan["items"]:
            if not item["excluded"]:
                continue
            multiplier = item.get("multiplier")
            if multiplier is None:
                multiplier = DEFAULT_EXCLUDE_STRENGTH
            lines.append(
                f"  {item['name']}: {item['source']:.3f} x {multiplier:.2f} -> {excluded_text(item['applied'])}"
            )
        lines.append(f"Excluded Final Total: {plan.get('excluded_final_total', 0.0):.3f}")
    if unknown_excludes:
        lines.append("Ignored unknown exclude rows: " + ", ".join(unknown_excludes))
    lines.append("Applied LoRAs:")
    if mode == "normalize":
        for item in plan["items"]:
            if item["excluded"]:
                multiplier = item.get("multiplier")
                if multiplier is None:
                    multiplier = DEFAULT_EXCLUDE_STRENGTH
                lines.append(
                    f"  [excluded] {item['name']}: {item['source']:.3f} x {multiplier:.2f} "
                    f"-> {excluded_text(item['applied'])}"
                )
            else:
                lines.append(
                    f"  {item['name']}: {item['source']:.3f} -> {applied_text(item['applied'])}"
                )
    else:
        for item in plan["items"]:
            if item["excluded"]:
                multiplier = item.get("multiplier")
                if multiplier is None:
                    multiplier = DEFAULT_EXCLUDE_STRENGTH
                lines.append(
                    f"  [excluded] {item['name']}: {item['source']:.3f} x {multiplier:.2f} "
                    f"-> {excluded_text(item['applied'])}"
                )
        for name, weight in plan["blend_rows"]:
            lines.append(f"  [blend {weight * 100:.1f}%] {name}")
        if plan["blend_rows"]:
            lines.append(
                f"  blended result applied at strength: "
                f"{applied_text(plan['applied_target_weight'])}"
            )
        elif not plan["excluded_names"]:
            lines.append("  (nothing to apply)")
    for warning in plan.get("warnings", []):
        lines.append(f"warning: {warning}")
    return "\n".join(lines)
