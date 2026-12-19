"""ED LoRA Random Selector — pure planning helpers.

Reads the enabled LoRA stack carried by a ``Power Lora Loader 💬ED`` pipe and
randomly overrides the model strength of ``lora_count`` chosen LoRAs.  Every
other stack row is **preserved** with its baseline strength:

  * when a connected ``LoRA Weight Normalizer 💬ED`` provides a normalize-mode
    baseline plan, non-selected rows keep the Normalizer's effective applied
    strengths (included rows: normalized/rounded; excluded rows:
    ``source x exclude multiplier`` rounded by ``rounding_exclude``);
  * otherwise (no connected Normalizer, or blend mode's included rows) rows
    keep the raw Power Loader source strengths.

``use_normalizer_excludes`` only controls the random candidate pool:

  * enabled (default): candidates are the Power Loader enabled rows minus the
    Normalizer's active exclude rows (only Normalize LoRAs are randomized);
    excluded rows are still preserved with their baseline strength;
  * disabled: candidates are all enabled Power Loader rows.

Each selected slot ``i`` draws a uniform model strength from its own
``model_{i}_s ~ model_{i}_e`` range (clamped to -10..10, reversed endpoints are
swapped) and rounds half-up to ``整数`` / ``1位小数点`` / ``2位小数点`` /
``3位小数点``.  ``seed=0`` picks a fresh seed per execution and records it in
the plan/INFO; ``seed>0`` reproduces the same selection.

The output stack keeps every unique enabled stack row in original Power Loader
order, with selected rows at their random strength and all other rows at their
baseline strength.  This module performs no model loading; the node applies the
plan and tests assert on the plan/report.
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


# <3> 按 lora_count 读取 Model{i}S / Model{i}E；缺省行使用默认范围（0.2 ~ 1.0）。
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


def _baseline_value(baseline_strengths, key, fallback):
    if baseline_strengths:
        value = baseline_strengths.get(key)
        if value is not None:
            try:
                number = float(value)
            except (TypeError, ValueError):
                number = None
            if number is not None and math.isfinite(number):
                return number
    return float(fallback)


# <4> 生成随机覆盖计划：候选池按 excluded_keys 过滤（开启 Normalizer 排除过滤时）；
# 未选中的行全部保留 baseline（Normalizer 有效强度或 Power Loader 原强度），
# 选中行按各自槽位 Model{i}S~E 采样并四舍五入；所有输出行保持原栈顺序。
def build_random_selection_plan(stack, lora_count=1, range_rows=None, *,
                               excluded_keys=(), excluded_multipliers=None,
                               excluded_rounding="关闭", baseline_strengths=None,
                               fixed_excluded_keys=None, remove_unselected=False,
                               preserve_fixed_source=False,
                               rounding=DEFAULT_RANDOM_ROUNDING,
                               seed=0, max_rows=MAX_RANDOM_LORAS):
    """Build a deterministic (for a fixed seed) random strength-override plan.

    ``stack`` rows are ``(name, model_strength, clip_strength)``.
    ``range_rows`` are ``(slot_index, start, end)``; missing slots fall back to
    ``DEFAULT_RANGE_S ~ DEFAULT_RANGE_E``.
    ``excluded_keys`` are normalized LoRA keys removed from the *random
    candidate pool* (they are still preserved in the output at baseline).
    ``baseline_strengths`` maps normalized keys to effective strengths for
    non-selected rows (typically the connected Normalizer's applied plan); rows
    missing from it keep their source strength.  For excluded/fixed rows
    without an explicit baseline, ``source x multiplier`` (rounded by
    ``excluded_rounding``) is used as their baseline.

    ``fixed_excluded_keys`` are the connected Normalizer's **active** exclude
    rows (toggle-on only); they default to ``excluded_keys``.  Unselected rows
    in this set are kept as fixed rows even when the candidate filter is off.

    ``remove_unselected=True`` deletes unselected rows from the output except
    active Normalizer-excluded rows (``fixed_excluded_keys``).  Rows whose
    exclude toggle is off are not in that set and can be removed unless
    randomly selected.  With the default False every row is preserved.

    ``preserve_fixed_source=True`` keeps fixed excluded rows in
    ``output_stack`` at their **source** strength while ``apply_rows`` still
    uses ``source x multiplier``.  Used for legacy downstream wiring where a
    downstream Normalizer will read the output pipe and apply its multiplier
    itself (avoiding applying it twice).
    """
    digits, rounding_label = resolve_random_rounding(rounding)
    try:
        count = int(lora_count or 0)
    except (TypeError, ValueError):
        count = 0
    count = max(0, min(count, int(max_rows)))
    seed_requested, effective_seed = _resolve_seed(seed)

    candidate_excluded = {normalize_name(key) for key in (excluded_keys or ())}
    fixed_excluded = (
        candidate_excluded if fixed_excluded_keys is None
        else {normalize_name(key) for key in (fixed_excluded_keys or ())}
    )
    multiplier_map = {
        normalize_name(key): _resolve_multiplier(value)
        for key, value in (excluded_multipliers or {}).items()
    }
    baseline_map = {
        normalize_name(key): value
        for key, value in (baseline_strengths or {}).items()
    }
    exclude_digits = _resolve_exclude_rounding_digits(excluded_rounding)

    entries = []
    candidates = []
    filtered_names = []
    duplicates = []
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
        is_fixed = key in fixed_excluded
        is_candidate = key not in candidate_excluded
        if is_fixed:
            multiplier = multiplier_map.get(key, 1.0)
            if key in baseline_map:
                applied = _baseline_value(baseline_map, key, source)
            else:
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
            baseline = applied
        else:
            baseline = _baseline_value(baseline_map, key, source)
        if is_candidate:
            candidates.append(name)
        else:
            filtered_names.append(name)
        entries.append({
            "kind": "candidate" if is_candidate else "filtered",
            "key": key,
            "name": name,
            "source": source,
            "baseline": baseline,
            "fixed_candidate": is_fixed,
        })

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
    output_stack = []
    apply_rows = []
    rows = []
    preserved = []
    fixed = []
    removed = []
    remove_unselected = bool(remove_unselected)
    for entry in entries:
        key = entry["key"]
        name = entry["name"]
        source = entry["source"]
        baseline_strength = float(entry["baseline"])
        if key in selected_by_key:
            item = selected_by_key[key]
            strength = float(item["strength"])
            kind = "selected"
        elif entry["fixed_candidate"]:
            info = fixed_meta[key]
            strength = float(info["applied"])
            fixed.append(dict(info))
            kind = "fixed"
            output_strength = float(info["source"]) if preserve_fixed_source else strength
        else:
            strength = baseline_strength
            kind = "preserved"
            if remove_unselected:
                removed.append({
                    "name": name,
                    "key": key,
                    "source": source,
                    "strength": strength,
                })
                continue
            preserved.append({
                "name": name,
                "key": key,
                "source": source,
                "strength": strength,
            })
        rows.append({
            "name": name,
            "key": key,
            "source": source,
            "baseline": baseline_strength,
            "strength": strength,
            "kind": kind,
        })
        if kind != "fixed" or not preserve_fixed_source:
            output_strength = strength
        output_stack.append((name, output_strength, 0.0))
        apply_rows.append((name, strength, 0.0))

    warnings = []
    total_stack_count = len(entries)
    if count == 0 and total_stack_count:
        extra = (
            "all non-fixed rows removed"
            if remove_unselected else "all rows preserved"
        )
        warnings.append(f"lora_count is 0: no LoRA strength randomized; {extra}")
    elif count > 0 and not candidates:
        warnings.append(
            "no candidate LoRAs available for random selection after filtering; "
            + ("kept fixed rows only" if remove_unselected else "all rows preserved")
        )
    if count > len(candidates) and count > 0:
        warnings.append(
            f"requested {count} LoRAs but only {len(candidates)} candidates "
            f"available; randomizing {selected_total}"
        )
    if duplicates:
        warnings.append("duplicate stack LoRA rows ignored: " + ", ".join(duplicates))

    return {
        "seed": effective_seed,
        "seed_requested": seed_requested,
        "rounding": rounding_label,
        "rounding_digits": digits,
        "requested_count": count,
        "remove_unselected": remove_unselected,
        "preserve_fixed_source": bool(preserve_fixed_source),
        "total_stack_count": total_stack_count,
        "candidate_count": len(candidates),
        "candidate_names": list(candidates),
        "filtered_excluded_names": filtered_names,
        "fixed_count": len(fixed),
        "fixed": fixed,
        "preserved_count": len(preserved),
        "preserved": preserved,
        "selected_count": len(selected),
        "selected": selected,
        "kept_count": len(rows),
        "removed_count": len(removed),
        "removed": removed,
        "rows": rows,
        "output_stack": output_stack,
        "apply_rows": apply_rows,
        "warnings": warnings,
    }


# <5> INFO 文本：种子、基线来源、舍入、Normalizer 排除过滤、候选、随机选中行、
# 保留的其他行与固定排除行。
def format_random_report(plan):
    lines = ["=== LoRA RANDOM SELECTOR ==="]
    if plan.get("seed_requested", 0) > 0:
        lines.append(f"Seed: {plan['seed']} (fixed)")
    else:
        lines.append(f"Seed: {plan['seed']} (fresh random; input seed=0)")
    lines.append(f"Strength Rounding: {plan['rounding']}")
    baseline_source = plan.get("baseline_source")
    if baseline_source:
        lines.append(f"Baseline Strength Source (other LoRAs): {baseline_source}")

    filter_enabled = plan.get("normalizer_excludes_enabled")
    if filter_enabled is not None:
        source = plan.get("normalizer_source")
        if filter_enabled:
            if source:
                relation = plan.get("normalizer_relation")
                suffix = ""
                if plan.get("normalizer_pipe_lock"):
                    suffix = ", pipe lock"
                elif relation == "downstream":
                    suffix = ", downstream"
                lines.append(
                    f"Normalizer Exclude Filter: on "
                    f"(LoRA Weight Normalizer #{source}{suffix})"
                )
                if plan.get("normalizer_pipe_lock"):
                    lines.append(
                        "Normalizer Exclude Source: LORA_PIPE lock metadata "
                        "(upstream Normalizer output)"
                    )
            else:
                lines.append(
                    "Normalizer Exclude Filter: on "
                    "(no connected LoRA Weight Normalizer; no rows removed)"
                )
            excluded_names = list(plan.get("normalizer_excluded_names") or [])
            if excluded_names:
                lines.append(
                    f"Normalizer Excluded LoRAs: {len(excluded_names)}: "
                    + ", ".join(excluded_names)
                )
        else:
            lines.append("Normalizer Exclude Filter: off (all enabled rows eligible)")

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
    if "remove_unselected" in plan:
        removed_list = list(plan.get("removed") or [])
        if plan.get("remove_unselected"):
            lines.append(
                "Remove Unselected LoRAs: on (kept selected + Normalizer-excluded "
                f"active rows; removed {len(removed_list)})"
            )
            if removed_list:
                lines.append(
                    f"Removed LoRAs: {len(removed_list)}: "
                    + ", ".join(item["name"] for item in removed_list)
                )
        else:
            lines.append("Remove Unselected LoRAs: off (all unselected rows preserved)")
    lines.append(f"Requested LoRAs: {plan['requested_count']}")
    lines.append(f"Selected LoRAs: {plan['selected_count']}")
    if plan["selected"]:
        lines.append("Selected (strength overridden by random):")
        digits = int(plan.get("rounding_digits", 2))
        for item in plan["selected"]:
            lines.append(
                f"  [{item['slot']}] {item['name']}: "
                f"{item['strength']:.{digits}f} "
                f"(Model{item['slot']}S~Model{item['slot']}E "
                f"{item['low']:g}~{item['high']:g})"
            )
    else:
        lines.append("Selected: (none - no strength overridden)")
    preserved = list(plan.get("preserved") or [])
    lines.append(f"Preserved Other LoRAs (not randomized): {len(preserved)}")
    for item in preserved:
        lines.append(f"  [kept] {item['name']}: {item['strength']:.3f}")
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


def format_selected_loras(plan):
    """Compact ``name: strength`` lines for the randomly selected LoRAs.

    Used as the ``SELECTED`` STRING output of LoRA Random Selector ED (e.g.
    wired into Save Image 🔔ED ``selected_loras`` metadata).  Empty string when
    nothing was selected.
    """
    digits = int((plan or {}).get("rounding_digits", 2))
    lines = []
    for item in (plan or {}).get("selected", []) or []:
        strength = float(item.get("strength", 0.0))
        lines.append(f"{item.get('name')}: {strength:.{digits}f}")
    return "\n".join(lines)
