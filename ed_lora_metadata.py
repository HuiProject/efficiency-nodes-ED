"""Image metadata helpers for ED LoRA info (Save Image 🔔ED / Load Image 💬ED).

The save node writes two layers of information into PNG text chunks:

* ``ed_seed`` / ``ed_selected_loras`` / ``ed_all_loras`` / ``ed_lora_info`` —
  plain-text keys for precise review and for :class:`LoadImage_ED`.
* ``parameters`` — an A1111-compatible block so generic "PNG Info" viewers
  (ComfyUI-Image-Saver's ``Load Image with Metadata``, A1111/Forge readers,
  etc.) show the same summary as soon as an image is selected.

This module is pure logic (no ComfyUI / torch imports) so it is easy to test.
"""

from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
import json
import re

ED_SEED_KEY = "ed_seed"
ED_SELECTED_KEY = "ed_selected_loras"
ED_ALL_KEY = "ed_all_loras"
ED_INFO_KEY = "ed_lora_info"
ED_METADATA_KEYS = (ED_SEED_KEY, ED_SELECTED_KEY, ED_ALL_KEY, ED_INFO_KEY)


def format_strength(value):
    """Format a LoRA strength concisely: 0.5 -> ``0.5``, 1.0 -> ``1``, 0.125 -> ``0.125``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == 0:
        return "0"
    text = f"{number:.4f}".rstrip("0").rstrip(".")
    return text or "0"


def _clean_lines(text):
    lines = []
    for raw in str(text or "").replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw.strip()
        if line:
            lines.append(line)
    return lines


def pipe_lora_rows(lora_pipe):
    """Return ``[(name, model_strength), ...]`` from an ED_LORA_PIPE-like object."""
    if lora_pipe is None:
        return []
    stack = getattr(lora_pipe, "stack", None)
    if stack is None and isinstance(lora_pipe, dict):
        stack = lora_pipe.get("stack")
    rows = []
    for row in stack or []:
        if not row:
            continue
        name = str(row[0])
        try:
            strength = float(row[1])
        except (TypeError, ValueError):
            strength = 0.0
        rows.append((name, strength))
    return rows


def format_lora_lines(rows):
    """``[(name, strength)]`` -> ``["name: strength", ...]``."""
    return [f"{name}: {format_strength(strength)}" for name, strength in rows or []]


def format_pipe_loras(lora_pipe):
    """All LoRAs carried by a pipe as ``name: strength`` lines."""
    return format_lora_lines(pipe_lora_rows(lora_pipe))


def parse_seed(value):
    """Parse a seed value (INT or numeric STRING; -1/empty -> -1)."""
    if value in (None, ""):
        return -1
    try:
        seed = int(float(value))
    except (TypeError, ValueError):
        return -1
    return seed if seed >= 0 else -1


def seed_from_parameters(parameters):
    """Read ``Seed: <int>`` from an A1111 ``parameters`` block; -1 when absent."""
    match = re.search(r"(?:^|,\s*)Seed:\s*(-?\d+)", str(parameters or ""))
    if not match:
        return -1
    try:
        seed = int(match.group(1))
    except (TypeError, ValueError):
        return -1
    return seed if seed >= 0 else -1


def expand_date_tokens(text, now=None):
    """Expand ``%date:FORMAT%`` tokens (yyyy/MM/dd/HH/mm/ss) in a path segment.

    ComfyUI's Python save path only expands ``%width%``/``%year%`` style tokens
    after token expansion in the frontend; doing the ``%date:...%`` expansion
    here keeps folder / filename separation working for API prompts too.
    """
    if not text or "%date:" not in str(text):
        return str(text or "")
    stamp = now or datetime.now()

    def _replace(match):
        fmt = match.group(1)
        for java, dollar in (
            ("yyyy", "%Y"), ("yy", "%y"), ("MM", "%m"), ("dd", "%d"),
            ("HH", "%H"), ("mm", "%M"), ("ss", "%S"),
        ):
            fmt = fmt.replace(java, dollar)
        try:
            return stamp.strftime(fmt)
        except ValueError:
            return match.group(0)

    return re.sub(r"%date:([^%]+)%", _replace, str(text))


def build_metadata(seed=-1, selected_loras="", lora_pipe=None, info="",
                   width=0, height=0, extra_info="", parameters_text=None,
                   all_loras_text=None):
    """Build PNG text chunks for the given metadata inputs.

    Returns ``(chunks, has_metadata)`` where ``chunks`` maps PNG text keywords
    to plain strings (ready for ``PngInfo.add_text``).  When ``parameters_text``
    is given (Civitai/A1111 metadata built by ``ed_civitai_metadata``) it is
    written verbatim; otherwise a minimal summary is synthesized when any ED
    metadata chunk exists.  When no metadata input was provided, ``chunks`` is
    empty and ``has_metadata`` is False so the save node keeps its legacy
    behaviour (only prompt/workflow chunks).
    """
    chunks = {}
    seed_value = parse_seed(seed)
    selected_lines = _clean_lines(selected_loras)
    if all_loras_text is not None:
        all_lines = _clean_lines(all_loras_text)
    else:
        all_lines = format_pipe_loras(lora_pipe)
    info_text = str(info or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    extra_lines = _clean_lines(extra_info)

    if seed_value >= 0:
        chunks[ED_SEED_KEY] = str(seed_value)
    if selected_lines:
        chunks[ED_SELECTED_KEY] = "\n".join(selected_lines)
    if all_lines:
        chunks[ED_ALL_KEY] = "\n".join(all_lines)
    if info_text:
        chunks[ED_INFO_KEY] = info_text

    if parameters_text:
        chunks["parameters"] = str(parameters_text)

    if not chunks:
        return chunks, False

    if chunks.get("parameters"):
        return chunks, True

    sections = []
    if selected_lines:
        sections.append("Selected LoRAs:\n" + "\n".join(selected_lines))
    if all_lines:
        sections.append("All LoRAs:\n" + "\n".join(all_lines))
    if info_text:
        sections.append("LoRA Info:\n" + info_text)
    if extra_lines:
        sections.append("Extra Info:\n" + "\n".join(extra_lines))
    body = "\n\n".join(sections)
    settings = (
        f"Steps: 0, Sampler: N/A, CFG scale: 1.0, "
        f"Seed: {seed_value if seed_value >= 0 else 0}, "
        f"Size: {int(width)}x{int(height)}, Model: Efficiency Nodes ED, Version: ComfyUI"
    )
    chunks["parameters"] = (body + "\n" + settings) if body else settings
    return chunks, True


def read_metadata_from_info(info):
    """Read ED metadata back from ``PIL.Image.info`` (or a dict of PNG text keys).

    Returns a dict: ``seed`` (int, -1 when unknown; falls back to the Seed in
    an A1111 ``parameters`` block), ``selected_loras``, ``all_loras`` and
    ``lora_info`` (plain strings, empty when absent).
    """
    info = info or {}
    seed = parse_seed(info.get(ED_SEED_KEY))
    if seed < 0:
        seed = seed_from_parameters(info.get("parameters", ""))
    return {
        "seed": seed,
        "selected_loras": str(info.get(ED_SELECTED_KEY) or ""),
        "all_loras": str(info.get(ED_ALL_KEY) or ""),
        "lora_info": str(info.get(ED_INFO_KEY) or ""),
    }


def format_lora_strength_summary(rows):
    """Single-line summary used in logs: ``name: strength, ...``."""
    return ", ".join(format_lora_lines(rows))


def round_half_up(value, digits):
    """Decimal half-up rounding helper (mirrors normalizer/randomizer rounding)."""
    quant = Decimal(1).scaleb(-int(digits))
    return float(Decimal(str(value)).quantize(quant, rounding=ROUND_HALF_UP))


def _parse_prompt(info):
    """Return the embedded API prompt dict (or None) from ``info["prompt"]``."""
    raw = (info or {}).get("prompt")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def _node_sort_key(item):
    key = item[0]
    try:
        return (0, int(key), "")
    except (TypeError, ValueError):
        return (1, 0, str(key))


def prompt_lora_rows(prompt, node_ids=None):
    """Best-effort LoRA rows from an embedded API prompt.

    Recognizes ``Power Lora Loader`` nodes (``lora_N`` dict rows with
    ``on/lora/strength``), ``LoraLoader``/``LoraLoaderModelOnly`` nodes
    (``lora_name/strength_model``) and ``LoRA Stacker`` style flat rows
    (``lora_name_N`` / ``lora_strength_N``).  Strengths are the values stored
    in the prompt (source strengths, not runtime normalized/random strengths).
    When ``node_ids`` is given only those prompt nodes are scanned.
    """
    if isinstance(prompt, str):
        try:
            prompt = json.loads(prompt)
        except (TypeError, ValueError):
            return []
    if not isinstance(prompt, dict):
        return []
    rows = []
    seen = set()

    def _add(name, strength):
        name = str(name or "").strip()
        if not name or name in ("None", "none"):
            return
        key = name.lower()
        if key in seen:
            return
        seen.add(key)
        try:
            value = float(strength)
        except (TypeError, ValueError):
            value = 1.0
        rows.append((name, value))

    allowed = None if node_ids is None else {str(item) for item in node_ids}
    for node_id, node in sorted(prompt.items(), key=_node_sort_key):
        if not isinstance(node, dict):
            continue
        if allowed is not None and str(node_id) not in allowed:
            continue
        class_type = str(node.get("class_type", ""))
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            continue
        if "Power Lora Loader" in class_type:
            entries = []
            for key, value in inputs.items():
                match = re.match(r"^lora_(\d+)$", str(key))
                if match and isinstance(value, dict):
                    entries.append((int(match.group(1)), value))
            entries.sort(key=lambda item: item[0])
            for _index, row in entries:
                if row.get("on") is False or row.get("on") in (0, "false", "False"):
                    continue
                name = row.get("lora", row.get("name"))
                strength = row.get("strength", row.get("model_strength", 1.0))
                _add(name, strength)
        elif class_type in ("LoraLoader", "LoraLoaderModelOnly"):
            _add(inputs.get("lora_name"), inputs.get("strength_model", 1.0))
        elif "LoRA Stacker" in class_type or "Lora Stacker" in class_type:
            entries = []
            for key, value in inputs.items():
                match = re.match(r"^lora_(?:name_)?(\d+)$", str(key))
                if match and value not in (None, "", "None"):
                    index = int(match.group(1))
                    strength = inputs.get(f"lora_strength_{index}",
                                          inputs.get(f"strength_{index}",
                                                     inputs.get(f"lora_{index}_strength", 1.0)))
                    entries.append((index, value, strength))
            entries.sort(key=lambda item: item[0])
            for _index, name, strength in entries:
                _add(name, strength)
    return rows


def prompt_seed(prompt):
    """Last-resort seed from sampler nodes in an embedded prompt; -1 if absent."""
    if isinstance(prompt, str):
        try:
            prompt = json.loads(prompt)
        except (TypeError, ValueError):
            return -1
    if not isinstance(prompt, dict):
        return -1
    for _node_id, node in sorted(prompt.items(), key=_node_sort_key):
        if not isinstance(node, dict):
            continue
        class_type = str(node.get("class_type", ""))
        if "Sampler" not in class_type and "KSampler" not in class_type:
            continue
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            continue
        for key in ("seed", "noise_seed"):
            value = inputs.get(key)
            if isinstance(value, bool) or value in (None, ""):
                continue
            try:
                seed = int(value)
            except (TypeError, ValueError):
                continue
            if seed > 0:
                return seed
    return -1


def selected_from_info_text(text):
    """Recover ``name: strength`` lines from a saved Selector INFO report."""
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    marker = "Selected (strength overridden by random):"
    if marker not in text:
        return ""
    block = text.split(marker, 1)[1]
    lines = []
    for raw in block.split("\n"):
        if not raw.strip():
            continue
        if not raw.startswith((" ", "\t")):
            break
        match = re.match(
            r"^\s+\[\d+\]\s+(.+?):\s+([-+]?\d+(?:\.\d+)?)\s*(?:\(|$)", raw
        )
        if match:
            lines.append(f"{match.group(1)}: {match.group(2)}")
    return "\n".join(lines)


def parameters_lora_rows(text):
    """A1111 ``<lora:name:strength>`` tags from a parameters block."""
    rows = []
    seen = set()
    for match in re.finditer(r"<lora:([^:>]+):([-+]?\d+(?:\.\d+)?)", str(text or "")):
        name = match.group(1).strip()
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        rows.append((name, float(match.group(2))))
    return rows


def synthesize_image_info(seed=-1, selected_loras="", all_loras=""):
    """Human-readable summary used when no raw INFO text was embedded."""
    selected_lines = _clean_lines(selected_loras)
    all_lines = _clean_lines(all_loras)
    if seed < 0 and not selected_lines and not all_lines:
        return ""
    lines = ["=== IMAGE LORA INFO ==="]
    lines.append(f"Seed: {seed}" if seed >= 0 else "Seed: (unknown)")
    lines.append(f"Selected LoRAs: {len(selected_lines)}")
    lines.extend(f"  {line}" for line in selected_lines)
    lines.append(f"All LoRAs: {len(all_lines)}")
    lines.extend(f"  {line}" for line in all_lines)
    return "\n".join(lines)


def resolve_image_metadata(info):
    """Resolve full image metadata from ED chunks with sensible fallbacks.

    Priority:
    * seed: ``ed_seed`` -> A1111 ``parameters`` ``Seed:`` -> embedded prompt sampler seed
    * selected_loras: ``ed_selected_loras`` -> Selector INFO "Selected (...)" section
    * all_loras: ``ed_all_loras`` -> embedded prompt LoRA rows -> A1111 ``<lora:...>`` tags
    * lora_info (INFO): raw ``ed_lora_info`` -> synthesized summary
    """
    info = info or {}
    direct = read_metadata_from_info(info)
    prompt = _parse_prompt(info)
    seed = direct["seed"]
    if seed < 0:
        seed = prompt_seed(prompt)
    selected = direct["selected_loras"].strip()
    if not selected and direct["lora_info"]:
        selected = selected_from_info_text(direct["lora_info"])
    all_text = direct["all_loras"].strip()
    if not all_text:
        rows = prompt_lora_rows(prompt)
        if not rows:
            rows = parameters_lora_rows(info.get("parameters", ""))
        all_text = "\n".join(format_lora_lines(rows))
    raw_info = direct["lora_info"].strip()
    info_text = raw_info or synthesize_image_info(seed, selected, all_text)
    return {
        "seed": seed,
        "selected_loras": selected,
        "all_loras": all_text,
        "lora_info": info_text,
    }
