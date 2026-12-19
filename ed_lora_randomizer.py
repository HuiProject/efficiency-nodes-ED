"""ED LoRA Random Selector — pure planning helpers.

Reads the enabled LoRA stack carried by a ``Power Lora Loader 💬ED`` pipe,
optionally removes rows that the workflow's ``LoRA Weight Normalizer 💬ED``
node lists as enabled exclude rows (so only the Normalize LoRAs remain), then
selects N distinct LoRAs and assigns each selected slot a random model strength
inside its own ``Model{slot}S ~ Model{slot}E`` range.

Parameters:
  * ``use_normalizer_excludes`` — handled by the node via
    :func:`ed_lora_normalizer.extract_normalizer_config` +
    :func:`ed_lora_normalizer.bind_normalizer_config`; this module just accepts
    the resolved ``excluded_keys`` / ``excluded_multipliers`` / ``excluded_rounding``.
    Rows matching ``excluded_keys`` are NOT randomized: they stay in the output
    pipe at their original source strength (so a downstream Normalizer applies
    them with its own multiplier) and are applied separately at
    ``source x multiplier`` (optional ``rounding_exclude`` digits) for this
    node's MODEL output.
  * ``lora_count`` — number of distinct LoRAs to sample (0..50).  When fewer
    candidates exist, all candidates are selected and a warning is recorded.
  * ``model_{i}_s`` / ``model_{i}_e`` — start/end of slot ``i``'s random model
    strength range (clamped to -10..10, reversed endpoints are swapped).
  * ``rounding`` — ``整数`` (0 decimals), ``1位小数点``, ``2位小数点`` or
    ``3位小数点``; sampled strengths are rounded half-up (四舍五入).
  * ``seed`` — 0 means a fresh random seed per execution (recorded in the plan
    and INFO so a run can be reproduced); >0 is a fixed deterministic seed.

This module performs no model loading; the node applies the plan to the base
model and tests assert on the plan/report.
"""

from __future__ import annotations

import math
import random
import secrets
from decimal import Decimal, ROUND_HALF_UP

try:
    from .xy_lora_ed import normalize_name
except ImportError:
    from xy_lora_ed import normalize_name


MAX_RANDOM_LORAS = 50
RANDOM_ROUNDING_OPTIONS = ("整数", "1位小数点", "2位小数点", "3位小数点")
DEFAULT_RANDOM_ROUNDING = "2位小数点"
STRENGTH_MIN = -10.0
STRENGTH_MAX = 10.0
DEFAULT_RANGE_S = 0.2
DEFAULT_RANGE_E = 1.0
DEFAULT_USE_NORMALIZER_EXCLUDES = True

_ROUNDING_ALIASES = {
    "整数": 0, "整数（0位）": 0, "整数(0位)": 0, "0位": 0, "0位小数点": 0,
    "保留0位小数点": 0, "int": 0, "integer": 0, "0": 0,
    "1位小数点": 1, "保留1位小数点": 1, "1位小数": 1, "1位": 1,
    "round1": 1, "round_1": 1, "1": 1,
    "2位小数点": 2, "保留2位小数点": 2, "2位小数": 2, "2位": 2,
    "round2": 2, "round_2": 2, "2": 2,
    "3位小数点": 3, "保留3位小数点": 3, "3位小数": 3, "3位": 3,
    "round3": 3, "round_3": 3, "3": 3,
}


# <1> 随机强度小数位选项：整数 / 1位 / 2位 / 3位（返回 digits 与规范标签）。
def resolve_random_rounding(value, default=DEFAULT_RANDOM_ROUNDING):
    """Return ``(digits, canonical_label)`` for a random-strength rounding."""
    raw_value = default if value in (None, "") else value
    raw = str(raw_value).strip()
    if raw in _ROUNDING_ALIASES:
        digits = _ROUNDING_ALIASES[raw]
        return digits, RANDOM_ROUNDING_OPTIONS[digits]
    lower = raw.lower()
    if lower in _ROUNDING_ALIASES:
        digits = _ROUNDING_ALIASES[lower]
        return digits, RANDOM_ROUNDING_OPTIONS[digits]
    raise ValueError(f"rounding 必须是 {RANDOM_ROUNDING_OPTIONS} 之一，收到 {value!r}")


# <2> 范围端点夹具：缺省/非法回退默认值，并夹在 -10..10（与 Sweep 的 Model S/E 一致）。
def resolve_strength_endpoint(value, default):
    if value in (None, ""):
        return float(default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(number):
        return float(default)
    return max(STRENGTH_MIN, min(STRENGTH_MAX, number))


def round_random_strength(value, digits):
    """Round a sampled strength half-up (四舍五入) to ``digits`` decimals."""
    digits = int(digits)
    quantum = Decimal(1).scaleb(-digits)
    result = float(Decimal(str(float(value))).quantize(quantum, rounding=ROUND_HALF_UP))
    return 0.0 if result == 0 else result


def _resolve_multiplier(value):
    if value in (None, ""):
        return 1.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(number):
        return 1.0
    return max(0.0, min(10.0, number))


def _resolve_exclude_rounding_digits(value):
    """Normalizer ``rounding_exclude`` label -> digits (None = full precision)."""
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = int(value)
        return number if number in (0, 1, 2) else None
    raw = str(value).strip()
    if raw in ("关闭", "off", "none", "disabled", "0", ""):
        return None
    if "1" in raw:
        return 1
    if "2" in raw:
        return 2
    return None


def _range_widget_value(row_values, index, side):
    """Accept the canonical ``model_{i}_s`` keys and legacy/API camel aliases."""
    side = side.lower()
    candidates = (
        f"model_{index}_{side}",
        f"Model{index}{side.upper()}",
        f"model{index}{side}",
        f"Model_{index}_{side.upper()}",
    )
    for key in candidates:
        if key in row_values and row_values[key] not in (None, ""):
            return row_values[key]
    return None


# <3> 按 lora_count 读取 Model{i}S / Model{i}E；缺省行使用默认范围。
def parse_range_rows(lora_count, row_values, max_rows=MAX_RANDOM_LORAS):
    """Return ``(clamped_count, [(index, start, end), ...])``."""
    try:
        count = int(lora_count or 0)
    except (TypeError, ValueError):
        count = 0
    count = max(0, min(count, int(max_rows)))
    row_values = row_values or {}
    rows = []
    for index in range(1, count + 1):
        start = resolve_strength_endpoint(
            _range_widget_value(row_values, index, "s"), DEFAULT_RANGE_S
        )
        end = resolve_strength_endpoint(
            _range_widget_value(row_values, index, "e"), DEFAULT_RANGE_E
        )
        rows.append((index, start, end))
    return count, rows


def _resolve_seed(seed):
    """Return ``(requested_int, effective_seed)``; 0/negative -> fresh seed."""
    try:
        requested = int(seed or 0)
    except (TypeError, ValueError):
        requested = 0
    if requested > 0:
        return requested, requested
    return requested, (secrets.randbits(31) or 1)


# <4> 生成随机选择计划：候选 = Power Loader 启用栈（去重）减去归一化排除行；
# 按 seed 抽样 lora_count 个不同 LoRA（保持栈顺序），逐个按槽位范围采样并四舍五入。
def build_random_selection_plan(stack, lora_count=1, range_rows=None, *,
                               excluded_keys=(), excluded_multipliers=None,
                               excluded_rounding="关闭",
                               rounding=DEFAULT_RANDOM_ROUNDING,
                               seed=0, max_rows=MAX_RANDOM_LORAS):
    """Build a deterministic (for a fixed seed) random LoRA selection plan.

    ``stack`` rows are ``(name, model_strength, clip_strength)``.
    ``range_rows`` are ``(slot_index, start, end)``; missing slots fall back to
    ``DEFAULT_RANGE_S ~ DEFAULT_RANGE_E``.  ``excluded_keys`` are normalized
    LoRA keys (``normalize_name``) excluded from random sampling when the node
    enables the LoRA Weight Normalizer exclude filter; matching stack rows are
    kept as fixed rows (applied at ``source x multiplier``, optional
    ``excluded_rounding`` half-up digits) and stay in ``output_stack`` at their
    original source strength for a downstream Normalizer.
    """
    digits, rounding_label = resolve_random_rounding(rounding)
    try:
        count = int(lora_count or 0)
    except (TypeError, ValueError):
        count = 0
    count = max(0, min(count, int(max_rows)))
    seed_requested, effective_seed = _resolve_seed(seed)

    excluded = {normalize_name(key) for key in (excluded_keys or ())}
    multiplier_map = {
        normalize_name(key): _resolve_multiplier(value)
        for key, value in (excluded_multipliers or {}).items()
    }
    exclude_digits = _resolve_exclude_rounding_digits(excluded_rounding)
    candidates = []
    filtered_names = []
    duplicates = []
    entries = []
    fixed_meta = {}
    seen = set()
    for row in stack or []:
        name = str(row[0])
        source = float(row[1])
        key = normalize_name(name)
        if key in seen:
            duplicates.append(name)
            continue
        seen.add(key)
        if key in excluded:
            multiplier = multiplier_map.get(key, 1.0)
            raw_applied = source * multiplier
            if exclude_digits is not None:
                applied = round_random_strength(raw_applied, exclude_digits)
            else:
                applied = 0.0 if raw_applied == 0 else round(raw_applied, 10)
            fixed_meta[key] = {
                "name": name,
                "key": key,
                "source": source,
                "multiplier": multiplier,
                "applied": applied,
            }
            filtered_names.append(name)
            entries.append(("fixed", key, name))
            continue
        candidates.append(name)
        entries.append(("candidate", key, name))

    range_map = {}
    for row in range_rows or []:
        if len(row) < 3:
            continue
        try:
            slot = int(row[0])
        except (TypeError, ValueError):
            continue
        if slot < 1:
            continue
        start = resolve_strength_endpoint(row[1], DEFAULT_RANGE_S)
        end = resolve_strength_endpoint(row[2], DEFAULT_RANGE_E)
        range_map[slot] = (start, end)

    rng = random.Random(effective_seed)
    selected_total = min(count, len(candidates))
    chosen_indices = (
        sorted(rng.sample(range(len(candidates)), selected_total))
        if selected_total > 0 else []
    )

    selected = []
    for slot, candidate_index in enumerate(chosen_indices, start=1):
        name = candidates[candidate_index]
        start, end = range_map.get(slot, (DEFAULT_RANGE_S, DEFAULT_RANGE_E))
        low, high = (start, end) if start <= end else (end, start)
        sampled = rng.uniform(low, high)
        strength = round_random_strength(sampled, digits)
        selected.append({
            "slot": slot,
            "name": name,
            "range_start": start,
            "range_end": end,
            "low": low,
            "high": high,
            "sampled": float(sampled),
            "strength": strength,
            "decimals": digits,
        })

    selected_by_key = {normalize_name(item["name"]): item for item in selected}
    fixed = []
    output_stack = []
    apply_rows = []
    for kind, key, name in entries:
        if kind == "fixed":
            info = fixed_meta[key]
            fixed.append(dict(info))
            # Downstream Normalizer expects the original source strength on the
            # pipe so it can apply its own exclude multiplier once.
            output_stack.append((name, float(info["source"]), 0.0))
            apply_rows.append((name, float(info["applied"]), 0.0))
        elif key in selected_by_key:
            strength = float(selected_by_key[key]["strength"])
            output_stack.append((name, strength, 0.0))
            apply_rows.append((name, strength, 0.0))

    warnings = []
    total_stack_count = len(candidates) + len(filtered_names)
    if count == 0:
        warnings.append("lora_count is 0: no LoRA selected (base model pass-through)")
    elif not candidates:
        warnings.append("no candidate LoRAs available after filtering")
    if count > len(candidates) and count > 0:
        warnings.append(
            f"requested {count} LoRAs but only {len(candidates)} candidates "
            f"available; selecting {selected_total}"
        )
    if duplicates:
        warnings.append("duplicate stack LoRA rows ignored: " + ", ".join(duplicates))

    return {
        "seed": effective_seed,
        "seed_requested": seed_requested,
        "rounding": rounding_label,
        "rounding_digits": digits,
        "requested_count": count,
        "total_stack_count": total_stack_count,
        "candidate_count": len(candidates),
        "candidate_names": list(candidates),
        "filtered_excluded_names": filtered_names,
        "fixed_count": len(fixed),
        "fixed": fixed,
        "selected_count": len(selected),
        "selected": selected,
        "output_stack": output_stack,
        "apply_rows": apply_rows,
        "warnings": warnings,
    }


# <5> INFO 文本：种子、舍入、Normalizer 排除过滤、候选数、选中 LoRA 与强度。
def format_random_report(plan):
    lines = ["=== LoRA RANDOM SELECTOR ==="]
    if plan.get("seed_requested", 0) > 0:
        lines.append(f"Seed: {plan['seed']} (fixed)")
    else:
        lines.append(f"Seed: {plan['seed']} (fresh random; input seed=0)")
    lines.append(f"Strength Rounding: {plan['rounding']}")

    filter_enabled = plan.get("normalizer_excludes_enabled")
    if filter_enabled is not None:
        source = plan.get("normalizer_source")
        if filter_enabled:
            if source:
                lines.append(
                    f"Normalizer Exclude Filter: on "
                    f"(LoRA Weight Normalizer #{source})"
                )
            else:
                lines.append(
                    "Normalizer Exclude Filter: on "
                    "(no LoRA Weight Normalizer node found; no rows removed)"
                )
            excluded_names = list(plan.get("normalizer_excluded_names") or [])
            lines.append(
                f"Normalizer Excluded LoRAs: {len(excluded_names)}"
                + (": " + ", ".join(excluded_names) if excluded_names else "")
            )
        else:
            lines.append("Normalizer Exclude Filter: off")

    lines.append(
        f"Candidate LoRAs (Power Loader enabled): {plan.get('total_stack_count', plan['candidate_count'])}"
    )
    lines.append(f"Available Candidates: {plan['candidate_count']}")
    filtered_names = list(plan.get("filtered_excluded_names") or [])
    if filtered_names:
        lines.append(
            f"Filtered By Normalizer Excludes: {len(filtered_names)}"
            ": " + ", ".join(filtered_names)
        )
    lines.append(f"Requested LoRAs: {plan['requested_count']}")
    lines.append(f"Selected LoRAs: {plan['selected_count']}")
    if plan["selected"]:
        lines.append("Selected:")
        digits = int(plan.get("rounding_digits", 2))
        for item in plan["selected"]:
            lines.append(
                f"  [{item['slot']}] {item['name']}: "
                f"{item['strength']:.{digits}f} "
                f"(Model{item['slot']}S~Model{item['slot']}E "
                f"{item['low']:g}~{item['high']:g})"
            )
    else:
        lines.append("Selected: (none - base model pass-through)")
    fixed = list(plan.get("fixed") or [])
    if fixed:
        lines.append(f"Fixed Excluded LoRAs (kept, not randomized): {len(fixed)}")
        for item in fixed:
            lines.append(
                f"  [fixed] {item['name']}: {item['source']:.3f} x "
                f"{item['multiplier']:.2f} -> {item['applied']:.3f}"
            )
    unknown = list(plan.get("normalizer_unknown_excludes") or [])
    if unknown:
        lines.append("Ignored unknown normalizer exclude rows: " + ", ".join(unknown))
    for warning in plan.get("warnings", []):
        lines.append(f"warning: {warning}")
    return "\n".join(lines)
