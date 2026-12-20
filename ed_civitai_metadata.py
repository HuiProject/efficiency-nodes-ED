"""Civitai-compatible A1111 metadata extraction for ED Save Image.

Civitai's upload parser reads the PNG ``parameters`` text chunk in A1111 format,
including the settings line (Steps / Sampler / CFG scale / Seed / Size / Model /
Lora hashes / Hashes).  This module builds that text from:

* the API ``prompt`` graph (sampler settings, prompts, model loader, LoRA rows),
* optional explicit overrides passed to the save node,
* AutoV2 hashes (first 12 hex of SHA-256) of the model and LoRA files, cached
  on disk so only the first save of a file pays the hashing cost.

Pure helpers avoid importing torch / ComfyUI so they can be unit-tested; the
file hashing helpers use ``folder_paths`` when available.
"""

import hashlib
import json
import os
import re

try:
    from .ed_lora_metadata import format_strength, prompt_lora_rows
except ImportError:  # direct module import in tests / scripts
    from ed_lora_metadata import format_strength, prompt_lora_rows

try:
    import folder_paths  # type: ignore
except Exception:  # pragma: no cover - outside ComfyUI
    folder_paths = None

# Based on ComfyUI-Image-Saver / Civitai sampler display names.
CIVITAI_SAMPLER_MAP = {
    "euler_ancestral": "Euler a",
    "euler": "Euler",
    "lms": "LMS",
    "heun": "Heun",
    "dpm_2": "DPM2",
    "dpm_2_ancestral": "DPM2 a",
    "dpmpp_2s_ancestral": "DPM++ 2S a",
    "dpmpp_2m": "DPM++ 2M",
    "dpmpp_sde": "DPM++ SDE",
    "dpmpp_2m_sde": "DPM++ 2M SDE",
    "dpmpp_3m_sde": "DPM++ 3M SDE",
    "dpm_fast": "DPM fast",
    "dpm_adaptive": "DPM adaptive",
    "ddim": "DDIM",
    "plms": "PLMS",
    "uni_pc_bh2": "UniPC",
    "uni_pc": "UniPC",
    "lcm": "LCM",
}

# Context Big ED output slot -> input key (used to trace linked context values).
CONTEXT_OUTPUT_SLOTS = {
    1: "model",
    2: "clip",
    3: "vae",
    4: "positive",
    5: "negative",
    6: "latent",
    7: "images",
    8: "seed",
    9: "steps",
    10: "step_refiner",
    11: "cfg",
    12: "ckpt_name",
    13: "sampler",
    14: "scheduler",
    15: "clip_width",
    16: "clip_height",
    17: "text_pos_g",
    18: "text_pos_l",
    19: "text_neg_g",
    20: "text_neg_l",
    21: "mask",
    22: "control_net",
    23: "lora_stack",
    24: "clip_encoder",
    25: "lora_pipe",
}

PREFERRED_KEYS = {
    "int": ("seed", "noise_seed", "steps", "value", "int", "number",
            "integer", "count", "cfg", "width", "height"),
    "float": ("cfg", "value", "float", "number", "denoise", "scale"),
    "sampler": ("sampler", "sampler_name", "value"),
    "scheduler": ("scheduler", "scheduler_name", "value"),
    "text": ("text", "prompt", "positive", "text_g", "text_l", "clip_l",
             "t5xxl", "value", "string", "wildcard_text", "populated_text",
             "text_a"),
    "model": ("unet_name", "ckpt_name", "model_name", "name", "value"),
}

_TEXT_LINK_KEYS = (
    "text", "string", "prompt", "positive", "negative", "conditioning",
    "conditioning_1", "conditioning_2", "conditioning_to", "conditioning_from",
    "value", "text_a", "text_b", "text_c", "text_d", "on_true", "on_false",
)

_MAX_DEPTH = 24
_HASH_CACHE = None
_HASH_CACHE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), ".ed_civitai_hash_cache.json"
)


def _is_link(value, prompt=None):
    if not (isinstance(value, (list, tuple)) and len(value) == 2):
        return False
    head, slot = value
    if isinstance(head, bool) or isinstance(slot, bool):
        return False
    if not isinstance(slot, int):
        return False
    if isinstance(head, (int, str)):
        return prompt is None or str(head) in prompt
    return False


def _to_int(value):
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or abs(number) == float("inf"):
        return None
    return int(number)


def _to_float(value):
    if isinstance(value, bool) or value is None or value == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or abs(number) == float("inf"):
        return None
    return number


def _to_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lower = value.strip().lower()
        if lower in ("true", "1", "yes", "on"):
            return True
        if lower in ("false", "0", "no", "off", ""):
            return False
    return bool(value)


def _coerce(value, kind):
    if kind == "int":
        return _to_int(value)
    if kind == "float":
        return _to_float(value)
    if kind == "bool":
        return _to_bool(value)
    if kind in ("sampler", "scheduler"):
        if value is None:
            return None
        text = str(value).strip()
        return text or None
    if value is None:
        return None
    text = str(value)
    return text if text != "" else None


def _resolve_input(prompt, value, kind, hint=None, depth=0):
    if depth > _MAX_DEPTH:
        return None
    if _is_link(value, prompt):
        return resolve_node_output(prompt, str(value[0]), int(value[1]), kind, hint, depth + 1)
    return _coerce(value, kind)


def _resolve_switch(prompt, inputs, kind, hint, depth):
    if "switch" not in inputs:
        return None
    switch_value = _resolve_input(prompt, inputs.get("switch"), "bool", "switch", depth)
    choice = "on_true" if switch_value else "on_false"
    if choice not in inputs:
        choice = "on_true" if "on_true" in inputs else "on_false"
    if choice in inputs:
        return _resolve_input(prompt, inputs[choice], kind, hint, depth)
    return None


def _generic_text(prompt, node, inputs, hint, depth):
    """Best-effort text resolution from scalar inputs / linked string inputs."""
    ctype = str(node.get("class_type", ""))
    scalars = []
    for key, value in inputs.items():
        if isinstance(value, str) and value.strip():
            if key.lower() in ("control_after_generate",):
                continue
            scalars.append((len(value), key, value))
    # Concat nodes: join every resolvable string input.
    lower = ctype.lower()
    if ("concatenate" in lower or "concat" in lower or "join" in lower) and not scalars:
        parts = []
        for key in sorted(inputs):
            if key.startswith("separator") or key in ("clip",):
                continue
            text = _resolve_input(prompt, inputs[key], "text", key, depth + 1)
            if isinstance(text, str) and text:
                parts.append(text)
        if parts:
            return "".join(parts)
    if scalars:
        if hint and hint in inputs:
            pass
        scalars.sort(reverse=True)
        for _length, _key, value in scalars:
            # Ignore seed-like / numeric-looking strings for text.
            if re.fullmatch(r"[-+]?\d+(?:\.\d+)?", value.strip()):
                continue
            return value
        return scalars[0][2]
    # Fall back to linked string-ish inputs (longest resolved value wins).
    best = None
    for key in sorted(inputs):
        if key not in _TEXT_LINK_KEYS and "text" not in key.lower() and "prompt" not in key.lower():
            continue
        value = inputs.get(key)
        if not _is_link(value, prompt):
            continue
        text = _resolve_input(prompt, value, "text", key, depth + 1)
        if isinstance(text, str) and text and (best is None or len(text) > len(best)):
            best = text
    return best


def resolve_node_output(prompt, node_id, slot, kind="text", hint=None, depth=0):
    """Resolve the value produced by ``prompt[node_id]`` output ``slot``."""
    if depth > _MAX_DEPTH or not isinstance(prompt, dict):
        return None
    node = prompt.get(str(node_id))
    if not isinstance(node, dict):
        return None
    ctype = str(node.get("class_type", ""))
    inputs = node.get("inputs") or {}
    if not isinstance(inputs, dict):
        return None

    # ED Context Big / rgthree-style context: map output slot to its input.
    if "Context Big" in ctype:
        key = CONTEXT_OUTPUT_SLOTS.get(int(slot))
        if key is None:
            return None
        if key in inputs:
            resolved = _resolve_input(prompt, inputs[key], kind, hint or (key if kind != "text" else "text"), depth + 1)
            if resolved is not None:
                return resolved
        if "base_ctx" in inputs and _is_link(inputs["base_ctx"], prompt):
            resolved = resolve_node_output(prompt, str(inputs["base_ctx"][0]), int(inputs["base_ctx"][1]), kind, hint, depth + 1)
            if resolved is not None:
                return resolved
        return None

    # Switch / If-Else nodes with switch + on_true/on_false.
    if "switch" in inputs and ("on_true" in inputs or "on_false" in inputs):
        resolved = _resolve_switch(prompt, inputs, kind, hint, depth + 1)
        if resolved is not None:
            return resolved

    keys = []
    if hint:
        keys.append(hint)
    keys.extend(PREFERRED_KEYS.get(kind, ()))
    seen = set()
    for key in keys:
        if key in seen:
            continue
        seen.add(key)
        if key in inputs:
            resolved = _resolve_input(prompt, inputs[key], kind, key, depth + 1)
            if resolved is not None:
                return resolved

    if kind == "text":
        return _generic_text(prompt, node, inputs, hint, depth + 1)

    # Generic numeric/text fallback for simple primitive/holder nodes.
    candidates = []
    for key, value in inputs.items():
        if _is_link(value, prompt):
            continue
        if key.lower() in ("control_after_generate",):
            continue
        coerced = _coerce(value, kind)
        if coerced is not None:
            candidates.append((key, coerced))
    if candidates:
        for key, coerced in candidates:
            if hint and (key == hint or key.endswith("_" + hint)):
                return coerced
        return candidates[0][1]
    # Link fallback for wrappers (e.g. Reroute, reroute-like pass-through).
    for key in sorted(inputs):
        value = inputs[key]
        if not _is_link(value, prompt) or key.lower() in ("clip", "model", "vae", "latent", "image", "images"):
            continue
        resolved = _resolve_input(prompt, value, kind, hint, depth + 1)
        if resolved is not None:
            return resolved
    return None


def resolve_conditioning_text(prompt, value, depth=0):
    """Extract prompt text from a conditioning input/link."""
    if depth > _MAX_DEPTH:
        return None
    if not _is_link(value, prompt):
        return _coerce(value, "text")
    node_id = str(value[0])
    node = prompt.get(node_id)
    if not isinstance(node, dict):
        return None
    ctype = str(node.get("class_type", ""))
    inputs = node.get("inputs") or {}
    if not isinstance(inputs, dict):
        return None

    if "ZeroOut" in ctype:
        return ""
    if "CLIPTextEncode" in ctype or "TextEncode" in ctype or "Conditioning" not in ctype:
        for key in ("text", "text_g", "text_l", "clip_l", "t5xxl", "positive", "prompt"):
            if key in inputs:
                text = _resolve_input(prompt, inputs[key], "text", key, depth + 1)
                if text is not None:
                    return text
    parts = []
    for key in sorted(inputs):
        lower = key.lower()
        if lower in ("clip", "mask", "control_net", "image", "images", "latent"):
            continue
        if "conditioning" in lower or lower in ("positive", "negative"):
            text = resolve_conditioning_text(prompt, inputs[key], depth + 1)
            if text:
                parts.append(text)
    if parts:
        return ", ".join(parts)
    # Fallback: direct text value or linked prompt/text input.
    for key in ("text", "prompt", "value", "string"):
        if key in inputs:
            text = _resolve_input(prompt, inputs[key], "text", key, depth + 1)
            if text:
                return text
    return None


def _walk_upstream(prompt, start_ids):
    """BFS upstream from node ids; returns ``[(node_id, depth), ...]``."""
    seen = set()
    order = []
    queue = []
    for start in start_ids:
        if start is None:
            continue
        node = prompt.get(str(start))
        if not isinstance(node, dict):
            continue
        for value in (node.get("inputs") or {}).values():
            if _is_link(value, prompt):
                queue.append((str(value[0]), 1))
    head = 0
    while head < len(queue):
        node_id, depth = queue[head]
        head += 1
        if node_id in seen:
            continue
        seen.add(node_id)
        order.append((node_id, depth))
        node = prompt.get(node_id)
        if not isinstance(node, dict):
            continue
        for value in (node.get("inputs") or {}).values():
            if _is_link(value, prompt):
                queue.append((str(value[0]), depth + 1))
    return order


def is_sampler_class(class_type):
    lower = str(class_type or "").lower()
    if any(token in lower for token in ("selector", "scheduler")):
        return False
    return ("ksampler" in lower) or ("sampler" in lower and "custom" in lower) or lower in (
        "sampler", "sampleradvanced",
    )


def find_sampler_node(prompt, save_node_id=None):
    """Pick the sampler node feeding the saved image (closest upstream), fallback highest id."""
    if not isinstance(prompt, dict):
        return None
    candidates = []
    if save_node_id is not None and str(save_node_id) in prompt:
        depth_map = {}
        for node_id, depth in _walk_upstream(prompt, [str(save_node_id)]):
            node = prompt.get(node_id)
            if isinstance(node, dict) and is_sampler_class(node.get("class_type")):
                depth_map[node_id] = depth
        if depth_map:
            def _key(item):
                node_id, depth = item
                try:
                    number = int(node_id)
                except (TypeError, ValueError):
                    number = -1
                return (depth, -number)
            candidates = sorted(depth_map.items(), key=_key)
    if candidates:
        return candidates[0][0]
    all_samplers = [
        node_id for node_id, node in prompt.items()
        if isinstance(node, dict) and is_sampler_class(node.get("class_type"))
    ]
    if not all_samplers:
        return None

    def _id_key(item):
        try:
            return (0, int(item))
        except (TypeError, ValueError):
            return (1, str(item))

    return sorted(all_samplers, key=_id_key)[-1]


def _context_node_for_sampler(prompt, sampler_inputs):
    for key in ("context", "context_opt"):
        value = sampler_inputs.get(key)
        if _is_link(value, prompt):
            node = prompt.get(str(value[0]))
            if isinstance(node, dict):
                return node
    return None


def _extract_model_name(prompt, sampler_id):
    start = [sampler_id] if sampler_id is not None else []
    order = _walk_upstream(prompt, start) if start else []
    walk_ids = [node_id for node_id, _depth in order]
    # Append remaining prompt nodes as a fallback scan.
    walk_ids += [node_id for node_id in prompt if node_id not in set(walk_ids)]
    for node_id in walk_ids:
        node = prompt.get(node_id)
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs") or {}
        if not isinstance(inputs, dict):
            continue
        for key in ("unet_name", "ckpt_name", "model_name", "gguf_name"):
            if key in inputs and not _is_link(inputs[key], prompt):
                value = inputs[key]
                if value not in (None, ""):
                    return str(value)
        ctype = str(node.get("class_type", ""))
        if "Loader" in ctype:
            for key, value in inputs.items():
                if ("name" in key.lower() or "model" in key.lower()) and isinstance(value, str) and value.strip():
                    if key.lower() in ("name", "model_name", "unet_name", "ckpt_name", "gguf_name"):
                        return value
    return ""


def relevant_lora_rows(prompt, sampler_id=None, save_node_id=None):
    """LoRA rows from the Power Loader chain actually feeding the saved image.

    Prefers the ``lora_pipe`` link on the sampler / its Context Big node;
    otherwise falls back to the closest upstream Power Lora Loader node.  This
    avoids merging rows from unrelated/disabled branches in large workflows.
    """
    if not isinstance(prompt, dict) or not prompt:
        return []
    node_ids = []
    sampler = prompt.get(str(sampler_id)) if sampler_id is not None else None
    if isinstance(sampler, dict):
        sampler_inputs = sampler.get("inputs") or {}
        ctx_node = _context_node_for_sampler(prompt, sampler_inputs)
        for node in (sampler, ctx_node):
            if not isinstance(node, dict):
                continue
            inputs = node.get("inputs") or {}
            value = inputs.get("lora_pipe") if isinstance(inputs, dict) else None
            if _is_link(value, prompt):
                source_id = str(value[0])
                source_node = prompt.get(source_id)
                if isinstance(source_node, dict) and "Power Lora Loader" in str(source_node.get("class_type", "")):
                    node_ids.append(source_id)
    if not node_ids:
        start = sampler_id if sampler_id is not None else save_node_id
        if start is not None and str(start) in prompt:
            order = _walk_upstream(prompt, [str(start)])
            if order:
                min_depth = None
                for node_id, depth in order:
                    node = prompt.get(node_id)
                    if not isinstance(node, dict):
                        continue
                    if "Power Lora Loader" in str(node.get("class_type", "")):
                        if min_depth is None or depth < min_depth:
                            min_depth = depth
                            node_ids = [node_id]
                        elif depth == min_depth:
                            node_ids.append(node_id)
    if not node_ids:
        return []
    return prompt_lora_rows(prompt, node_ids=node_ids)


def extract_generation_info(prompt, extra_pnginfo=None, save_node_id=None,
                            lora_rows=None, overrides=None):
    """Extract generation parameters from the executed API prompt graph.

    Returns a dict with keys: found_sampler, positive, negative, steps, cfg,
    sampler, scheduler, denoise, seed, model_name, lora_rows.
    """
    overrides = overrides or {}
    info = {
        "found_sampler": False,
        "positive": "",
        "negative": "",
        "steps": None,
        "cfg": None,
        "sampler": "",
        "scheduler": "",
        "denoise": None,
        "seed": None,
        "model_name": "",
        "lora_rows": list(lora_rows or []),
    }
    if not isinstance(prompt, dict):
        prompt = {}
    sampler_id = find_sampler_node(prompt, save_node_id) if prompt else None
    if lora_rows is None:
        info["lora_rows"] = relevant_lora_rows(prompt, sampler_id=sampler_id, save_node_id=save_node_id)
    if sampler_id is not None:
        sampler = prompt.get(sampler_id) or {}
        inputs = sampler.get("inputs") or {}
        if not isinstance(inputs, dict):
            inputs = {}
        info["found_sampler"] = True
        # Steps / CFG / sampler / scheduler / seed / denoise.
        info["steps"] = _resolve_input(prompt, inputs.get("steps"), "int", "steps")
        info["cfg"] = _resolve_input(prompt, inputs.get("cfg"), "float", "cfg")
        if "sampler_name" in inputs:
            info["sampler"] = _resolve_input(prompt, inputs.get("sampler_name"), "sampler", "sampler") or ""
        elif "sampler" in inputs:
            info["sampler"] = _resolve_input(prompt, inputs.get("sampler"), "sampler", "sampler") or ""
        info["scheduler"] = _resolve_input(prompt, inputs.get("scheduler"), "scheduler", "scheduler") or ""
        seed = None
        if "seed" in inputs:
            seed = _resolve_input(prompt, inputs.get("seed"), "int", "seed")
        if seed is None and "noise_seed" in inputs:
            seed = _resolve_input(prompt, inputs.get("noise_seed"), "int", "noise_seed")
        if seed is None:
            # SamplerCustomAdvanced: noise input points at a RandomNoise node.
            for key in ("noise", "guider", "sampler"):
                value = inputs.get(key)
                if _is_link(value, prompt):
                    node = prompt.get(str(value[0])) or {}
                    node_inputs = node.get("inputs") or {}
                    if "noise_seed" in node_inputs:
                        seed = _resolve_input(prompt, node_inputs.get("noise_seed"), "int", "noise_seed")
                        if seed is not None:
                            break
                    if "seed" in node_inputs:
                        seed = _resolve_input(prompt, node_inputs.get("seed"), "int", "seed")
                        if seed is not None:
                            break
        info["seed"] = seed
        info["denoise"] = _resolve_input(prompt, inputs.get("denoise"), "float", "denoise")

        ctx_node = _context_node_for_sampler(prompt, inputs)
        ctx_inputs = (ctx_node or {}).get("inputs") or {}

        # Positive / negative conditioning.
        positive_value = None
        for key in ("positive", "positive_opt", "positive_conditioning"):
            if key in inputs and inputs[key] not in (None, ""):
                positive_value = inputs[key]
                break
        if positive_value is None:
            for key in ("positive", "positive_opt"):
                if key in ctx_inputs and ctx_inputs[key] not in (None, ""):
                    positive_value = ctx_inputs[key]
                    break
        if positive_value is not None:
            text = resolve_conditioning_text(prompt, positive_value)
            if text:
                info["positive"] = text

        negative_value = None
        for key in ("negative", "negative_opt", "negative_conditioning"):
            if key in inputs and inputs[key] not in (None, ""):
                negative_value = inputs[key]
                break
        if negative_value is None:
            for key in ("negative", "negative_opt"):
                if key in ctx_inputs and ctx_inputs[key] not in (None, ""):
                    negative_value = ctx_inputs[key]
                    break
        if negative_value is not None:
            text = resolve_conditioning_text(prompt, negative_value)
            if text is not None:
                info["negative"] = text

        # Missing steps/cfg fallback: Context Big inputs if not resolved through links.
        if info["steps"] is None and "steps" in ctx_inputs:
            info["steps"] = _resolve_input(prompt, ctx_inputs.get("steps"), "int", "steps")
        if info["cfg"] is None and "cfg" in ctx_inputs:
            info["cfg"] = _resolve_input(prompt, ctx_inputs.get("cfg"), "float", "cfg")
        if not info["sampler"] and "sampler" in ctx_inputs:
            info["sampler"] = _resolve_input(prompt, ctx_inputs.get("sampler"), "sampler", "sampler") or ""
        if not info["scheduler"] and "scheduler" in ctx_inputs:
            info["scheduler"] = _resolve_input(prompt, ctx_inputs.get("scheduler"), "scheduler", "scheduler") or ""
        if info["seed"] is None and "seed" in ctx_inputs:
            info["seed"] = _resolve_input(prompt, ctx_inputs.get("seed"), "int", "seed")

        info["model_name"] = _extract_model_name(prompt, sampler_id)
    elif prompt:
        info["model_name"] = _extract_model_name(prompt, None)

    # Explicit overrides from Save Image optional inputs.
    for key in ("positive", "negative", "model_name"):
        override = overrides.get(key)
        if isinstance(override, str) and override.strip():
            info[key] = override.strip()
    for key, kind in (("steps", "int"), ("cfg", "float"), ("seed", "int"),
                      ("sampler", "sampler"), ("scheduler", "scheduler")):
        override = overrides.get(key)
        if override in (None, ""):
            continue
        converted = _coerce(override, kind)
        if converted is not None:
            info[key] = converted

    return info


def strip_model_extension(name):
    text = os.path.basename(str(name or "").replace("\\", "/"))
    for suffix in (".safetensors", ".sft", ".ckpt", ".pt", ".pth", ".bin",
                   ".gguf", ".onnx", ".pkl"):
        if text.lower().endswith(suffix):
            return text[: -len(suffix)]
    return text


def _resolve_path(name, folder_keys):
    raw = str(name or "").strip()
    if not raw:
        return None
    if os.path.isabs(raw) and os.path.isfile(raw):
        return raw
    normalized = raw.replace("\\", "/")
    if os.path.isabs(normalized) and os.path.isfile(normalized):
        return normalized
    if folder_paths is None:
        return None
    for key in folder_keys:
        try:
            path = folder_paths.get_full_path(key, raw)
        except Exception:
            path = None
        if path and os.path.isfile(path):
            return path
    return None


def _load_hash_cache():
    global _HASH_CACHE
    if _HASH_CACHE is None:
        try:
            with open(_HASH_CACHE_PATH, "r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            _HASH_CACHE = loaded if isinstance(loaded, dict) else {}
        except Exception:
            _HASH_CACHE = {}
    return _HASH_CACHE


def _save_hash_cache():
    try:
        tmp_path = _HASH_CACHE_PATH + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(_HASH_CACHE or {}, handle, ensure_ascii=False, indent=0)
        os.replace(tmp_path, _HASH_CACHE_PATH)
    except Exception as error:  # pragma: no cover - cache write is best effort
        print(f"[ED-CIVITAI] hash cache write failed: {error}")


def auto_v2_hash(path):
    """Return the first 12 hex characters (AutoV2) of the file's SHA-256."""
    if not path or not os.path.isfile(path):
        return ""
    try:
        stat = os.stat(path)
    except OSError:
        return ""
    cache = _load_hash_cache()
    key = os.path.normcase(os.path.abspath(path))
    entry = cache.get(key)
    if (isinstance(entry, dict) and entry.get("size") == stat.st_size
            and entry.get("mtime_ns") == stat.st_mtime_ns and entry.get("hash")):
        return str(entry["hash"])
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as error:
        print(f"[ED-CIVITAI] cannot hash {path}: {error}")
        return ""
    value = digest.hexdigest()[:12].upper()
    cache[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "hash": value}
    _save_hash_cache()
    print(f"[ED-CIVITAI] hashed {os.path.basename(path)} -> {value}")
    return value


def lora_hashes_for_rows(lora_rows):
    """Return ``[(display_name, hash), ...]`` for pipe/prompt LoRA rows."""
    result = []
    seen = set()
    for row in lora_rows or []:
        if isinstance(row, dict):
            name = row.get("name", "")
        elif isinstance(row, (list, tuple)) and row:
            name = row[0]
        else:
            name = row
        stem = strip_model_extension(name)
        if not stem or stem.lower() in seen:
            continue
        seen.add(stem.lower())
        path = _resolve_path(name, ("loras",))
        digest = auto_v2_hash(path) if path else ""
        result.append((stem, digest))
    return result


def model_hash_for_name(model_name):
    if not model_name:
        return ""
    keys = ["checkpoints", "diffusion_models", "unet", "unet_gguf", "gguf"]
    path = _resolve_path(model_name, keys)
    if path is None and folder_paths is not None:
        try:
            for key in list(folder_paths.folder_names_and_paths.keys()):
                if key in keys or key in ("checkpoints",):
                    continue
                candidate = folder_paths.get_full_path(key, model_name)
                if candidate and os.path.isfile(candidate):
                    path = candidate
                    break
        except Exception:
            path = None
    return auto_v2_hash(path) if path else ""


def civitai_sampler_display(sampler, scheduler=""):
    sampler_text = str(sampler or "").strip()
    if not sampler_text:
        return "Euler"
    display = CIVITAI_SAMPLER_MAP.get(sampler_text, sampler_text.replace("_", " "))
    schedule = str(scheduler or "").strip().lower()
    if schedule == "karras" and not display.endswith("Karras"):
        display += " Karras"
    elif schedule == "exponential" and not display.endswith("Exponential"):
        display += " Exponential"
    return display


def _format_number(value, default="0"):
    number = _to_float(value)
    if number is None:
        return default
    if float(number).is_integer():
        return str(int(number))
    return f"{number:g}"


def build_civitai_parameters(generation, width, height, fallback_seed=-1):
    """Build an A1111/Civitai-compatible ``parameters`` text."""
    generation = generation or {}
    positive = str(generation.get("positive") or "").strip()
    negative = str(generation.get("negative") or "").strip()
    seed_value = generation.get("seed")
    if seed_value is None:
        seed_value = int(fallback_seed) if fallback_seed not in (None, "") and int(fallback_seed) >= 0 else 0
    try:
        seed_value = int(seed_value)
    except (TypeError, ValueError):
        seed_value = 0
    steps_value = generation.get("steps")
    try:
        steps_value = int(steps_value) if steps_value is not None else 0
    except (TypeError, ValueError):
        steps_value = 0
    cfg_text = _format_number(generation.get("cfg"), "1")
    sampler_text = civitai_sampler_display(generation.get("sampler"), generation.get("scheduler"))
    scheduler_text = str(generation.get("scheduler") or "").strip()
    model_name = str(generation.get("model_name") or "").strip()
    model_stem = strip_model_extension(model_name) if model_name else "Unknown"
    model_hash = model_hash_for_name(model_name)

    lora_rows = generation.get("lora_rows") or []
    hash_pairs = lora_hashes_for_rows(lora_rows)
    lora_hash_map = {name: digest for name, digest in hash_pairs if digest}

    parts = [
        f"Steps: {steps_value}",
        f"Sampler: {sampler_text}",
    ]
    if scheduler_text:
        parts.append(f"Schedule type: {scheduler_text}")
    parts.extend([
        f"CFG scale: {cfg_text}",
        f"Seed: {seed_value}",
        f"Size: {int(width)}x{int(height)}",
    ])
    denoise = _to_float(generation.get("denoise"))
    if denoise is not None and abs(denoise - 1.0) > 1e-6:
        parts.append(f"Denoising strength: {_format_number(denoise)}")
    if model_hash:
        parts.append(f"Model hash: {model_hash}")
    parts.append(f"Model: {model_stem}")
    if lora_hash_map:
        parts.append(
            'Lora hashes: "'
            + ", ".join(f"{name}: {digest}" for name, digest in lora_hash_map.items())
            + '"'
        )
    parts.append("Version: ComfyUI")
    hashes = {}
    if model_hash:
        hashes["model"] = model_hash
    for name, digest in lora_hash_map.items():
        hashes[f"LORA:{name}"] = digest
    if hashes:
        parts.append("Hashes: " + json.dumps(hashes, separators=(",", ":"), ensure_ascii=False))

    prompt_block = f"{positive}\nNegative prompt: {negative}"
    return prompt_block + "\n" + ", ".join(parts)
