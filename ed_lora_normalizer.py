"""ED LoRA Weight Normalizer — pure planning helpers.

Replicates the StarNodes ``Star Dynamic LoRA Weight`` math (``normalize`` /
``blend``) for a stack that already lives in an ED ``Power Lora Loader 💬ED``
pipe, so a workflow never has to duplicate LoRA rows or strengths into the
normalizer node.

Node-owned parameters are only ``mode``, ``target_weight`` and the exclude
rows.  Excluded LoRAs are kept OUTSIDE the normalised total and are applied
at their original Power Loader strengths (for example a 4-step accelerator
LoRA that must stay at 1.0 while the style stack is normalised).

This module performs no model loading; it turns a pipe stack plus the
exclude rows into a deterministic apply plan the node executes and the tests
assert on.
"""

from __future__ import annotations

try:
    from .xy_lora_ed import normalize_name
except ImportError:
    from xy_lora_ed import normalize_name

MAX_EXCLUDE_LORAS = 50
VALID_MODES = ("normalize", "blend")
_EPS = 1e-9


# <1> 只读取 exclude_count 以内的排除行；"None"/空值/关闭开关的行不进入计划。
def parse_exclude_rows(exclude_count, row_values, max_rows=MAX_EXCLUDE_LORAS):
    """Return ``(clamped_count, [(row_index, name), ...])`` for active rows.

    Each row has a Power Loader-style enable toggle ``exclude_lora_{i}_toggle``
    (default ``True`` so legacy rows without the toggle keep working).  A row
    whose toggle is off stays in the workflow but does not exclude its LoRA.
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
        rows.append((index, str(name)))
    return count, rows


# <2> 把排除行映射为规范化的栈键（Windows 路径大小写无关，去重）。
def resolve_exclusions(row_names, available_loras=None, stack=None):
    """Map exclude rows onto canonical stack names.

    Returns ``(matched_keys, matched_names, unknown_names)`` where keys use
    ``normalize_name`` so stack filtering is deterministic on Windows.
    Unknown / stale names are reported but never raise.
    """
    canonical = {}
    for item in stack or []:
        canonical.setdefault(normalize_name(item[0]), str(item[0]))
    for name in available_loras or []:
        canonical.setdefault(normalize_name(name), str(name))
    matched_keys, matched_names, unknown = [], [], []
    for requested in row_names or []:
        key = normalize_name(requested)
        if key in canonical:
            if key not in matched_keys:
                matched_keys.append(key)
                matched_names.append(canonical[key])
        else:
            unknown.append(str(requested))
    return matched_keys, matched_names, unknown


# <3> 构建可复现的应用计划：normalize 按比例缩放、排除行保持原强度；
# blend 把非排除行按绝对值权重平均成一个 LoRA 再以 target_weight 应用。
def build_normalizer_plan(stack, mode="normalize", target_weight=1.0, excluded_keys=()):
    """Build the deterministic apply plan for an enabled pipe stack.

    ``stack`` rows are ``(name, model_strength, clip_strength)`` in Power
    Loader order; ``excluded_keys`` are ``normalize_name`` keys.

    Plan keys:
      mode, target_weight, original_total, factor
      items          stack order dicts: {name, source, clip, excluded, applied}
      blend_rows     [(name, blend_weight)] for included rows (blend mode)
      included_names / excluded_names / warnings
    """
    resolved_mode = str(mode or "normalize").strip().lower()
    if resolved_mode not in VALID_MODES:
        raise ValueError(f"mode 必须是 {VALID_MODES} 之一，收到 {mode!r}")
    try:
        target = float(target_weight if target_weight is not None else 1.0)
    except (TypeError, ValueError):
        target = 1.0
    target = max(0.0, target)

    excluded = {str(key) for key in (excluded_keys or ())}
    items = []
    for row in stack or []:
        name, model_strength, clip_strength = row
        items.append({
            "name": str(name),
            "key": normalize_name(name),
            "source": float(model_strength),
            "clip": float(clip_strength),
            "excluded": normalize_name(name) in excluded,
            "applied": float(model_strength),
        })

    included = [row for row in items if not row["excluded"]]
    included_total = sum(abs(row["source"]) for row in included)
    factor = 1.0
    if resolved_mode == "normalize":
        if included_total > _EPS:
            factor = target / included_total
            for row in included:
                row["applied"] = row["source"] * factor
    else:
        # blend：排除行保留原强度，非排除行合并成一个 LoRA 以 target_weight 应用。
        for row in included:
            row["applied"] = 0.0

    blend_rows = []
    if resolved_mode == "blend" and included:
        denom = included_total if included_total > _EPS else 1.0
        blend_rows = [(row["name"], abs(row["source"]) / denom) for row in included]

    warnings = []
    if not items:
        warnings.append("Power Loader pipe stack is empty (all rows off?)")
    elif included and included_total <= _EPS:
        warnings.append("included LoRAs total strength is 0; normalize factor stays 1.0")
    if not included and items:
        warnings.append("all LoRAs are excluded; normalizer only re-applies them at original strength")

    return {
        "mode": resolved_mode,
        "target_weight": target,
        "original_total": included_total,
        "factor": factor,
        "items": items,
        "blend_rows": blend_rows,
        "included_names": [row["name"] for row in included],
        "excluded_names": [row["name"] for row in items if row["excluded"]],
        "warnings": warnings,
    }


# <4> 生成与 Star 节点同风格、并标注排除行的 INFO 文本。
def format_normalizer_report(plan, unknown_excludes=()):
    lines = []
    mode = plan["mode"]
    if mode == "normalize":
        lines.append("=== NORMALIZE MODE ===")
        lines.append(f"Target Total Weight: {plan['target_weight']:.2f}")
        lines.append(f"Original Total (included): {plan['original_total']:.4f}")
        lines.append(f"Normalization Factor: {plan['factor']:.4f}")
    else:
        lines.append("=== BLEND MODE ===")
        lines.append(f"Target Weight: {plan['target_weight']:.2f}")
        lines.append(f"Included LoRAs blended together: {len(plan['blend_rows'])}")
    if plan["excluded_names"]:
        lines.append("Excluded (kept at original strength):")
        for name in plan["excluded_names"]:
            lines.append(f"  {name}")
    if unknown_excludes:
        lines.append("Ignored unknown exclude rows: " + ", ".join(unknown_excludes))
    lines.append("Applied LoRAs:")
    if mode == "normalize":
        for item in plan["items"]:
            if item["excluded"]:
                lines.append(f"  [excluded] {item['name']}: {item['source']:.3f} (kept)")
            else:
                lines.append(f"  {item['name']}: {item['source']:.3f} -> {item['applied']:.3f}")
    else:
        for item in plan["items"]:
            if item["excluded"]:
                lines.append(f"  [excluded] {item['name']}: {item['source']:.3f} (kept)")
        for name, weight in plan["blend_rows"]:
            lines.append(f"  [blend {weight * 100:.1f}%] {name}")
        if plan["blend_rows"]:
            lines.append(f"  blended result applied at strength: {plan['target_weight']:.3f}")
        elif not plan["excluded_names"]:
            lines.append("  (nothing to apply)")
    for warning in plan.get("warnings", []):
        lines.append(f"warning: {warning}")
    return "\n".join(lines)
