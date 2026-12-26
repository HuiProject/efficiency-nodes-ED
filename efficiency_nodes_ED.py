# Efficiency Nodes ExtendeD - Expansion of Efficiency Nodes for ComfyUI. Significant UX improvements.
# by NyaamZ - 2023 - 2025
# https://github.com/NyaamZ/efficiency-nodes-ED

# 00b4e6d4-922e-4a3b-943e-33a467587fe1

import os
import sys
import re
import json
import math
import nodes
import torch
import numpy as np

from PIL import Image, ImageDraw, ImageFont
from PIL.PngImagePlugin import PngInfo

from pathlib import Path #For embedding stacker ED
from functools import reduce # For regional ED

# Get the absolute path of various directories
my_dir = os.path.dirname(os.path.abspath(__file__))
custom_nodes_dir = os.path.abspath(os.path.join(my_dir, '..'))
comfy_dir = os.path.abspath(os.path.join(my_dir, '..', '..'))

# Append comfy_dir to sys.path & import files
sys.path.append(comfy_dir)
from comfy_extras.nodes_upscale_model import UpscaleModelLoader, ImageUpscaleWithModel
from comfy_extras.nodes_rebatch import LatentRebatch
from server import PromptServer

import comfy.sd
import comfy.utils

try:
    from .xy_lora_ed import (
        EDLoraPipe, EDLoraSweepPlan, EDLoraAxisValue, combine_sweep_stacks,
        generate_sweep_values, stack_fingerprint, normalize_sweep_rows,
        normalize_sweep_axis, normalize_name, format_lora_names,
        clip_strengths_changed,
    )
except ImportError:
    from xy_lora_ed import (
        EDLoraPipe, EDLoraSweepPlan, EDLoraAxisValue, combine_sweep_stacks,
        generate_sweep_values, stack_fingerprint, normalize_sweep_rows,
        normalize_sweep_axis, normalize_name, format_lora_names,
        clip_strengths_changed,
    )
try:
    from .xy_lora_compat import XYLoraAxisValue, LegacyOverlayAxisValue, get_axis_plan, merge_partial_stack
except ImportError:
    from xy_lora_compat import XYLoraAxisValue, LegacyOverlayAxisValue, get_axis_plan, merge_partial_stack
try:
    from .xy_plot_ed import EDXYPlot
except ImportError:
    from xy_plot_ed import EDXYPlot
try:
    from .xy_inputs_ed import NODE_CLASS_MAPPINGS as ED_XY_INPUT_MAPPINGS
except ImportError:
    from xy_inputs_ed import NODE_CLASS_MAPPINGS as ED_XY_INPUT_MAPPINGS
try:
    from .legacy_compat_ed import NODE_CLASS_MAPPINGS as ED_LEGACY_COMPAT_MAPPINGS
except ImportError:
    from legacy_compat_ed import NODE_CLASS_MAPPINGS as ED_LEGACY_COMPAT_MAPPINGS
try:
    from .legacy_pipeline_ed import NODE_CLASS_MAPPINGS as ED_LEGACY_PIPELINE_MAPPINGS
except ImportError:
    from legacy_pipeline_ed import NODE_CLASS_MAPPINGS as ED_LEGACY_PIPELINE_MAPPINGS
try:
    from .xy_legacy_ed import NODE_CLASS_MAPPINGS as ED_LEGACY_XY_MAPPINGS
except ImportError:
    from xy_legacy_ed import NODE_CLASS_MAPPINGS as ED_LEGACY_XY_MAPPINGS
try:
    from .ed_context_contract import build_context_io, context_to_tuple, new_context
except ImportError:
    from ed_context_contract import build_context_io, context_to_tuple, new_context
try:
    from .krea2_nag_ed import NODE_CLASS_MAPPINGS as KREA2_NAG_ED_MAPPINGS
except ImportError:
    from krea2_nag_ed import NODE_CLASS_MAPPINGS as KREA2_NAG_ED_MAPPINGS
try:
    from .ed_lora_randomizer import (
        MAX_RANDOM_LORAS,
        RANDOM_ROUNDING_OPTIONS as RANDOM_STRENGTH_ROUNDING_OPTIONS,
        DEFAULT_RANDOM_ROUNDING,
        DEFAULT_USE_NORMALIZER_EXCLUDES,
        parse_range_rows as parse_random_range_rows,
        build_random_selection_plan,
        format_random_report,
        format_selected_loras as format_random_selected_loras,
    )
except ImportError:
    from ed_lora_randomizer import (
        MAX_RANDOM_LORAS,
        RANDOM_ROUNDING_OPTIONS as RANDOM_STRENGTH_ROUNDING_OPTIONS,
        DEFAULT_RANDOM_ROUNDING,
        DEFAULT_USE_NORMALIZER_EXCLUDES,
        parse_range_rows as parse_random_range_rows,
        build_random_selection_plan,
        format_random_report,
        format_selected_loras as format_random_selected_loras,
    )

try:
    from .ed_lora_normalizer import (
        MAX_EXCLUDE_LORAS as NORM_MAX_EXCLUDE_LORAS,
        ROUNDING_OPTIONS as NORM_ROUNDING_OPTIONS,
        parse_exclude_rows, resolve_exclusions, resolve_exclude_plan,
        build_normalizer_plan, format_normalizer_report, legacy_rounding_pair,
        extract_normalizer_config, bind_normalizer_config,
        build_cell_normalizer_plan, normalized_cell_stack,
        normalizer_pipe_stack, normalizer_pipe_locks,
    )
except ImportError:
    from ed_lora_normalizer import (
        MAX_EXCLUDE_LORAS as NORM_MAX_EXCLUDE_LORAS,
        ROUNDING_OPTIONS as NORM_ROUNDING_OPTIONS,
        parse_exclude_rows, resolve_exclusions, resolve_exclude_plan,
        build_normalizer_plan, format_normalizer_report, legacy_rounding_pair,
        extract_normalizer_config, bind_normalizer_config,
        build_cell_normalizer_plan, normalized_cell_stack,
        normalizer_pipe_stack, normalizer_pipe_locks,
    )

try:
    from .ed_lora_metadata import (
        ED_METADATA_KEYS,
        build_metadata as build_lora_metadata,
        read_metadata_from_info as read_lora_metadata_from_info,
        resolve_image_metadata as resolve_lora_image_metadata,
        format_lora_lines as format_lora_metadata_lines,
        format_strength as format_lora_strength,
        pipe_lora_rows as extract_pipe_lora_rows,
        prompt_lora_rows as extract_prompt_lora_rows,
        parse_seed,
        expand_date_tokens as expand_ed_date_tokens,
    )
    from .ed_civitai_metadata import (
        extract_generation_info as extract_civitai_generation_info,
        build_civitai_parameters,
    )
except ImportError:
    from ed_lora_metadata import (
        ED_METADATA_KEYS,
        build_metadata as build_lora_metadata,
        read_metadata_from_info as read_lora_metadata_from_info,
        resolve_image_metadata as resolve_lora_image_metadata,
        format_lora_lines as format_lora_metadata_lines,
        format_strength as format_lora_strength,
        pipe_lora_rows as extract_pipe_lora_rows,
        prompt_lora_rows as extract_prompt_lora_rows,
        parse_seed,
        expand_date_tokens as expand_ed_date_tokens,
    )
    from ed_civitai_metadata import (
        extract_generation_info as extract_civitai_generation_info,
        build_civitai_parameters,
    )

sys.path.remove(comfy_dir)

# ED 自带工具实现，避免运行时导入 efficiency-nodes-comfyui。
try:
    from .core.tsc_utils import *
except ImportError:
    from core.tsc_utils import *

# Append custom_nodes_dir to sys.path
sys.path.append(custom_nodes_dir)

NODES = nodes.NODE_CLASS_MAPPINGS
# ComfyUI validates combo connection types by their full value list. Keeping
# this identical to core lets Scheduler Selector and Context Big connect to ED.
SCHEDULERS = list(comfy.samplers.KSampler.SCHEDULERS)
_LEGACY_SCHEDULER_ALIASES = {
    "AYS SD1": "ays",
    "AYS SDXL": "ays",
    "AYS SVD": "ays_30",
    "GITS": "gits",
    "GITS[coeff=1.2]": "gits",
}


def normalize_scheduler(scheduler):
    """Normalize saved legacy labels and reject values absent from core."""
    value = scheduler[0] if isinstance(scheduler, (tuple, list)) else scheduler
    value = str(value)
    resolved = _LEGACY_SCHEDULER_ALIASES.get(value, value)
    if resolved not in SCHEDULERS:
        raise ValueError(
            f"ED scheduler '{value}' is unavailable in this ComfyUI build. "
            f"Choose one of: {', '.join(SCHEDULERS)}"
        )
    return resolved

##############################################################################################################
##############################################################################################################
#                                                                                                   ED                                                                                                                #
##############################################################################################################
##############################################################################################################


##############################################################################################################
# ED rgthree Context
_all_ed_context_input_output_data = {
  "base_ctx": ("base_ctx", "RGTHREE_CONTEXT", "CONTEXT"),
  "model": ("model", "MODEL", "MODEL"),
  "clip": ("clip", "CLIP", "CLIP"),
  "vae": ("vae", "VAE", "VAE"),
  "positive": ("positive", "CONDITIONING", "POSITIVE"),
  "negative": ("negative", "CONDITIONING", "NEGATIVE"),
  "latent": ("latent", "LATENT", "LATENT"),
  "images": ("images", "IMAGE", "IMAGE"),
  "seed": ("seed", "INT", "SEED"),
  "steps": ("steps", "INT", "STEPS"),
  "step_refiner": ("step_refiner", "INT", "STEP_REFINER"),
  "cfg": ("cfg", "FLOAT", "CFG"),
  "ckpt_name": ("ckpt_name", folder_paths.get_filename_list("checkpoints"), "CKPT_NAME"),
  "sampler": ("sampler", comfy.samplers.KSampler.SAMPLERS, "SAMPLER"),
  "scheduler": ("scheduler", SCHEDULERS, "SCHEDULER"),
  "clip_width": ("clip_width", "INT", "CLIP_WIDTH"),
  "clip_height": ("clip_height", "INT", "CLIP_HEIGHT"),
  "text_pos_g": ("text_pos_g", "STRING", "TEXT_POS_G"),
  "text_pos_l": ("text_pos_l", "STRING", "TEXT_POS_L"),
  "text_neg_g": ("text_neg_g", "STRING", "TEXT_NEG_G"),
  "text_neg_l": ("text_neg_l", "STRING", "TEXT_NEG_L"),
  "mask": ("mask", "MASK", "MASK"),
  "control_net": ("control_net", "CONTROL_NET", "CONTROL_NET"),
  "lora_stack": ("lora_stack", "LORA_STACK", "LORA_STACK"),
  "clip_encoder": ("clip_encoder", "CLIP_ENCODER", "CLIP_ENCODER"),
  "lora_pipe": ("lora_pipe", "ED_LORA_PIPE", "LORA_PIPE"),
  "xy_raw_positive": ("xy_raw_positive", "STRING", "XY_RAW_POSITIVE"),
  "xy_raw_negative": ("xy_raw_negative", "STRING", "XY_RAW_NEGATIVE"),
  "cnet_stack": ("cnet_stack", "CONTROL_NET_STACK", "CNET_STACK"),
}

_ED_CONTEXT_OPTIONAL_INPUTS, _ED_CONTEXT_RETURN_TYPES, _ED_CONTEXT_RETURN_NAMES = build_context_io(
    _all_ed_context_input_output_data,
    force_input_types=("INT", "STRING", "FLOAT"),
    force_input_names=("sampler", "scheduler", "ckpt_name"),
)


def new_context_ed(base_ctx, **kwargs):
    return new_context(_all_ed_context_input_output_data, base_ctx, **kwargs)


def context_2_tuple_ed(ctx, inputs_list=None):
    return context_to_tuple(_all_ed_context_input_output_data, ctx, inputs_list)


def _resolve_ed_lora_pipe(value):
    """Accept an ED pipe directly or a Context Big payload carrying one.

    Context Big's CONTEXT and LORA_PIPE outputs are both useful in a graph,
    and older saved workflows occasionally linked the context payload into a
    node that expected the pipe.  Unwrapping the local dictionary is harmless
    for the canonical typed connection and gives a deterministic diagnostic
    instead of silently reporting ``none``.
    """
    if isinstance(value, EDLoraPipe):
        return value
    if isinstance(value, dict):
        nested = value.get("lora_pipe")
        if isinstance(nested, EDLoraPipe):
            return nested
    nested = getattr(value, "lora_pipe", None)
    return nested if isinstance(nested, EDLoraPipe) else value


class ContextBig_ED:
    """ED-owned Context Big that preserves every ED pipeline field."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": dict(_ED_CONTEXT_OPTIONAL_INPUTS), "hidden": {}}

    RETURN_TYPES = _ED_CONTEXT_RETURN_TYPES
    RETURN_NAMES = _ED_CONTEXT_RETURN_NAMES
    FUNCTION = "convert"
    CATEGORY = "Efficiency Nodes/Context"

    def convert(self, base_ctx=None, **kwargs):
        context = new_context_ed(base_ctx, **kwargs)
        overrides = [key for key, value in kwargs.items() if value is not None]
        pipe = context.get("lora_pipe")
        pipe_fp = getattr(pipe, "fingerprint", None)
        available_names = [
            str(name).replace("/", "\\").rsplit("\\", 1)[-1]
            for name in (getattr(pipe, "available_loras", []) or [])
        ]
        print(
            "[ED-CORE] Context Big "
            f"overrides={overrides or ['base only']} "
            f"raw_prompts={context.get('xy_raw_positive') is not None and context.get('xy_raw_negative') is not None} "
            f"lora_pipe={pipe is not None} "
            f"fingerprint={pipe_fp or 'none'} available_rows={len(available_names)} "
            f"available_names={available_names}"
        )
        return context_2_tuple_ed(context)

##############################################################################################################
# CASHE
cashe_ed = {
    "ultra_bbox_detector": [],
    "ultra_segm_detector": [],
    "sam_model": [],
    "upscaler": []
}
MAX_CASHE_UPSCALER = 2
MAX_CASHE_ULTRALYTICS = 2

class ED_Cashe:
    @staticmethod
    def cashload(cashe_type, model_name):
        global cashe_ed
        for entry in cashe_ed[cashe_type]:
            if entry[0] == model_name:
                print(f"\r{message('Efficiency Nodes ED:')} using saved {cashe_type} cashe - {entry[0]}")
                return entry[1]
        return None
        
    @staticmethod
    def cashsave(cashe_type, model_name, model, max_cashe):
        global cashe_ed
        if len(cashe_ed[cashe_type])>= max_cashe:
            cashe_ed[cashe_type].pop(0)
        cashe_ed[cashe_type].append([model_name, model])
        print(f"\r{message('Efficiency Nodes ED:')} save {cashe_type} cashe - {model_name}")
        return

############################################################################################################
# UTILS
class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False

class ED_Util:
    any_typ = AnyType("*")

    @staticmethod
    def try_install_custom_node(extension_name, custom_node_url):
        # 【独立运行】ED 不再通过 ComfyUI-Manager 自动安装或调用外部插件。
        raise RuntimeError(
            f"[ED-OPTIONAL] {extension_name} 未启用。该功能是可选适配器，"
            "请单独安装对应插件后重试；ED 不会修改其他插件目录。"
        )

    @staticmethod
    def get_image_size(image):
        samples = image.movedim(-1, 1)
        size = samples.shape[3], samples.shape[2]
        return size

    @staticmethod
    def get_latent_size(latent, ORIGINAL_VALUES=False):
        lc = latent.copy()
        size = lc["samples"].shape[3], lc["samples"].shape[2]
        if ORIGINAL_VALUES == False:
            size = size[0] * 8, size[1] * 8
        return size

    @staticmethod
    def apply_load_lora(lora_stack, ckpt, clip, show_node=""):
        lora_params = []
        lora_params.extend(lora_stack)
        
        def recursive_load_lora(lora_params, ckpt, clip, folder_paths, lora_count):
            if len(lora_params) == 0:
                return ckpt, clip

            lora_name, strength_model, strength_clip = lora_params[0]
            
            lora_count += 1
            lora_model_info = f"{os.path.splitext(os.path.basename(lora_name))[0]}({round(strength_model, 2)},{round(strength_clip, 2)})"
            print(f"  [{lora_count}] lora(mod,clip): {lora_model_info}")
            if not os.path.isabs(lora_name):
                lora_model, lora_clip = nodes.LoraLoader().load_lora(
                    ckpt, clip, lora_name, strength_model, strength_clip)
            else:
                lora, metadata = comfy.utils.load_torch_file(
                    lora_name, safe_load=True, return_metadata=True)
                lora_model, lora_clip = comfy.sd.load_lora_for_models(
                    ckpt, clip, lora, strength_model, strength_clip, lora_metadata=metadata)

            # Call the function again with the new lora_model and lora_clip and the remaining tuples
            return recursive_load_lora(lora_params[1:], lora_model, lora_clip, folder_paths, lora_count)
        
        if show_node:
            print(f"\033[36m{show_node} - Lora load(Not use cashe):\033[0m")
        print(f"Lora:")
        lora_count = 0
        
        # Unpack lora parameters from the first element of the list for now
        lora_name, strength_model, strength_clip = lora_params[0]
        lora_model, lora_clip = recursive_load_lora(lora_params, ckpt, clip, folder_paths, lora_count)

        return lora_model, lora_clip
        
    @staticmethod
    def strip_comments(text):
        def replacer(match):
            s = match.group(0)
            if s.startswith('/'):
                return " " # note: a space and not an empty string
            else:
                return s
        pattern = re.compile(
            r'//.*?$|/\*.*?\*/|\'(?:\\.|[^\\\'])*\'|"(?:\\.|[^\\"])*"',
            re.DOTALL | re.MULTILINE
        )
        return re.sub(pattern, replacer, text)

    @staticmethod
    def vae_encode(vae, pixels, is_tiled = False, tile_size = 512):
        if is_tiled:
            latent = nodes.VAEEncodeTiled().encode(vae, pixels, tile_size=tile_size, overlap=64, temporal_size=64, temporal_overlap=8)[0]
            print(f"\r{message('Efficient Nodes ED:')} use tiled VAE encode (tile size:{tile_size})")
        else:
            latent = nodes.VAEEncode().encode(vae, pixels)[0]
        return latent

    @staticmethod
    def vae_decode(vae, latent, is_tiled = False, tile_size = 512):
        if is_tiled:
            images = nodes.VAEDecodeTiled().decode(vae, latent, tile_size)[0]
            print(f"\r{message('Efficient Nodes ED:')} use tiled VAE decode (tile size:{tile_size})")
        else:
            images = nodes.VAEDecode().decode(vae, latent)[0]
        return images

    @staticmethod
    def ultra_detector_model(model_name, type):    
        detector_type = "ultra_" + type + "_detector"
        if model_name is None or model_name == "None":
            return None                
        cash = ED_Cashe.cashload(detector_type, model_name)
        if cash is not None:
            return cash
        
        if 'UltralyticsDetectorProvider' not in NODES:
            ED_Util.try_install_custom_node('ComfyUI Impact Subpack', 'https://github.com/ltdrdata/ComfyUI-Impact-Subpack')
        
        if type == "bbox":
            model = NODES['UltralyticsDetectorProvider']().doit(model_name)[0]
        else:
            model = NODES['UltralyticsDetectorProvider']().doit(model_name)[1]
        ED_Cashe.cashsave(detector_type, model_name, model, MAX_CASHE_ULTRALYTICS)
        return model

    @staticmethod
    def load_sam_model(model_name, device_mode):
        if model_name == "None" or model_name is None:                
            return None
        cash = ED_Cashe.cashload("sam_model", model_name)
        if cash is not None:
            return cash

        if 'SAMLoader' not in NODES:
            ED_Util.try_install_custom_node('ComfyUI Impact Subpack', 'https://github.com/ltdrdata/ComfyUI-Impact-Subpack')

        sam = NODES['SAMLoader']().load_model(model_name, device_mode)[0]
        ED_Cashe.cashsave("sam_model", model_name, sam, MAX_CASHE_ULTRALYTICS)
        return sam

    @staticmethod
    def load_upscale_model(model_name):
        cash = ED_Cashe.cashload("upscaler", model_name)
        if cash is not None:
            return cash
        model = UpscaleModelLoader().load_model(model_name)[0]
        ED_Cashe.cashsave("upscaler", model_name, model, MAX_CASHE_UPSCALER)
        return model

    @staticmethod
    def get_widget_value(prompt, node, widget_name):
        # workflow = extra_pnginfo["workflow"] if "workflow" in extra_pnginfo else { "nodes": [] }
        # node_id = None
        # for node in workflow["nodes"]:
            # name = node["type"]
            # if "properties" in node:
                # if "Node name for S&R" in node["properties"]:
                    # name = node["properties"]["Node name for S&R"]
            # if name == node_name:
                # node_id = node["id"]
                # break
            # if "title" in node:
                # name = node["title"]
            # if name == node_name:
                # node_id = node["id"]
                # break
        
        if node is not None and node["mode"] == 0:
            values = prompt[str(node["id"])]
            if "inputs" in values:
                if widget_name in values["inputs"]:
                    value = values["inputs"][widget_name]
                    if isinstance(value, list):
                        raise ValueError("Converted widgets are not supported via named reference, use the inputs instead.")
                    return value
            
        return None

    #@staticmethod
    # def workflow_to_map(workflow):
        # nodes = {}
        # links = {}
        # for link in workflow['links']:
        # links[link[0]] = link[1:]
        # for node in workflow['nodes']:
        # nodes[str(node['id'])] = node
        # return nodes, links
        # for link in nodes[my_unique_id]['outputs'][0]['links']:
        # link_node_id = links[link][2]

                # for node in workflow["nodes"]:
                    # node_id = node["id"]
                    # if node["type"] == "Apply LoRA 💬ED" and node["id"] == link_node_id:
                        # if node["properties"]["Turn on Applry Lora"] == True:
                            # print(f"\033[36mEfficient Loader ED:Apply LoRA ED is linked, Lora loading is pending.\033[0m")
                            # use_apply_lora = True
                        # break

class wildcard_ED:
    wildcards_dir = os.path.abspath(os.path.join(custom_nodes_dir, "ComfyUI-Impact-Pack/wildcards"))
    
    @staticmethod
    def sq_wildcard(text, iterate_count):
        def read_wildcard(match, card_name, operation, counter, iterate_count):
            file_path = os.path.join(wildcard_ED.wildcards_dir, f"{card_name}.txt")
            
            if not os.path.isfile(file_path):
                raise Exception(f"Efficient nodes ED: wildcard file ({card_name}.txt) is not found.")

            with open(file_path, "r") as file:
                lines = file.readlines()

            if not lines:
                raise Exception(f"Efficient nodes ED: wildcard file ({card_name}.txt) is empty.")

            length = len(lines)

            # 🔥 순환 처리 (핵심 수정 부분)
            if operation == "ASC":
                counter = ((counter - 1 + iterate_count) % length) + 1
            elif operation == "DSC":
                counter = ((counter - 1 - iterate_count) % length) + 1
            else:
                operation = "FIX"
                counter = max(1, min(counter, length))  # FIX는 범위 제한

            result = lines[counter - 1].strip()
            match_after = f"__{card_name}__#{operation}{counter}"

            print(
                f"     {match} >> {message('counter:')}: "
                f"{warning('#' + operation + str(counter))}, "
                f"{message('replaced text:')} {warning(result)}"
            )

            return result, match_after

        global get_booru_tag_id, get_booru_tag_text_b
        text_b = get_booru_tag_text_b

        card_files, _ = folder_paths.recursive_search(wildcard_ED.wildcards_dir)

        pattern = r"(__[\w.\-+/*\\]+?__#[A-Z]{3}[0-9]*)"
        matches = re.findall(pattern, text)

        if matches:
            print(f"\r{message('Efficient nodes ED:')} sequential wildcards processing -")

            for match in matches:
                card_name, operation_counter = match.split('__#')
                card_name = card_name[2:]
                operation, counter = operation_counter[:3], int(operation_counter[3:])

                if card_name.replace('/', '\\') + ".txt" in card_files:
                    wc_text, match_after = read_wildcard(
                        match, card_name, operation, counter, iterate_count
                    )
                    text_b = text_b.replace(match, match_after)
                else:
                    raise Exception(f"Efficient nodes ED: wildcard file ({match}) is not found.")

                text = text.replace(match, wc_text)

            PromptServer.instance.send_sync("ed-node-feedback", {
                "node_id": get_booru_tag_id,
                "widget_name": "text_b",
                "type": "text",
                "data": text_b
            })

        return text

    @staticmethod
    def process(text, model, clip, clip_encoder, seed, iterate_count=1):
        pattern1 = r"(__[\w.\-+/*\\]+?__)"
        matches1 = re.findall(pattern1, text)
        pattern2 = r'<lora:([^>]+)>'
        matches2 = re.findall(pattern2, text)
        pattern3 = r'(?<!\\)\{((?:[^{}]|(?<=\\)[{}])*?)(?<!\\)\}'
        matches3 = re.findall(pattern3, text)
        if not matches1 and not matches2 and not matches3:
            return model, clip, BNK_EncoderWrapper.imp_encode(text, clip, clip_encoder), text
        
        text = wildcard_ED.sq_wildcard(text, iterate_count)

        if 'ImpactWildcardEncode' not in NODES:
            ED_Util.try_install_custom_node('ComfyUI Impact Pack', 'https://github.com/ltdrdata/ComfyUI-Impact-Pack')

        processed = []
        result = NODES['ImpactWildcardEncode'].process_with_loras(wildcard_opt=text, model=model, clip=clip, clip_encoder=clip_encoder, seed=seed, processed=processed)

        return result + (processed[1],)


class BNK_EncoderWrapper:
    
    def __init__(self, token_normalization, weight_interpretation):
        self.token_normalization = token_normalization
        self.weight_interpretation = weight_interpretation

    def encode(self, clip, text):
        if 'BNK_CLIPTextEncodeAdvanced' not in NODES:
            ED_Util.try_install_custom_node('Advanced CLIP Text Encode', 'https://github.com/BlenderNeko/ComfyUI_ADV_CLIP_emb')

        return NODES['BNK_CLIPTextEncodeAdvanced']().encode(clip, text, self.token_normalization, self.weight_interpretation)

    @staticmethod
    def imp_encode(text, clip, clip_encoder=None):        
        if clip_encoder is None:
            return nodes.CLIPTextEncode().encode(clip, text)[0]
        else:
            return clip_encoder.encode(clip, text)[0]

##############################################################################################################
# LoRA Stacker ED
class LoRA_Stacker_ED:
    MODES = ["simple", "advanced"]
    MAX_LORA_COUNT = 9
    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {
                "input_mode": (cls.MODES,),
                "lora_count": ("INT", {"default": 3, "min": 0, "max": cls.MAX_LORA_COUNT, "step": 1}),
            }
        }        

        for i in range(1, cls.MAX_LORA_COUNT +1):
            inputs["required"][f"lora_name_{i}"] = (["None"] + folder_paths.get_filename_list("loras"),)
            inputs["required"][f"lora_wt_{i}"] = ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01})
            inputs["required"][f"model_str_{i}"] = ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01})
            inputs["required"][f"clip_str_{i}"] = ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01})

        for i in range(1, cls.MAX_LORA_COUNT +1):
            inputs["required"][f"lora_name_{i}_toggle"] = ("BOOLEAN", {"default": True,})

        inputs["optional"] = {
            "lora_stack": ("LORA_STACK",),
            "Clear LoRAs": (["Clear LoRAs"], ),
        }
        return inputs

    RETURN_TYPES = ("LORA_STACK",)
    RETURN_NAMES = ("LORA_STACK",)
    FUNCTION = "lora_stacker_ed"
    CATEGORY = "Efficiency Nodes/Stackers"

    def lora_stacker_ed(self, input_mode, lora_count, lora_stack=None, **kwargs):
        loras = []

        if lora_count > 0:
            for i in range(1, lora_count + 1):
                lora_name = kwargs.get(f"lora_name_{i}")
                toggle = kwargs.get(f"lora_name_{i}_toggle")

                if not lora_name or lora_name == "None" or not toggle:
                    continue  # 조건 불만족 시 스킵

                if input_mode == "simple":
                    lora_weight = round(kwargs.get(f"lora_wt_{i}", 0), 2)
                    if lora_weight != 0:
                        loras.append((lora_name, lora_weight, lora_weight))
                else:
                    model_str = round(kwargs.get(f"model_str_{i}", 0), 2)
                    clip_str = round(kwargs.get(f"clip_str_{i}", 0), 2)
                    if model_str != 0:
                        loras.append((lora_name, model_str, clip_str))

        # lora_stack 처리
        if lora_stack:
            loras.extend([l for l in lora_stack if l[0] != "None"])

        # print(f"\033[36mloras:{(loras,)}\033[0m")
        return (loras,)

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return_value = True
        names = ["None"] + folder_paths.get_filename_list("loras")

        if kwargs['lora_count'] > 0:
            # 【兼容动态数量】只校验当前启用数量，隐藏槽位中的旧文件名不应阻止执行。
            for i in range(1, kwargs['lora_count'] + 1):
                name = kwargs[f"lora_name_{i}"]
                if not name in names:
                    return_value = f"Lora not found: {name}"
                    raise Exception(f"\033[30m \033[101mLoRA Stacker ED: LoRA '{name}' is not found\033[0m")
                    break
        
        return return_value

##############################################################################################################
# Embedding Stacker ED
class Embedding_Stacker_ED:
    MAX_EMBEDDING_COUNT = 9
    @classmethod
    def INPUT_TYPES(cls):
        inputs = {
            "required": {
                "positive_embeddings_count": ("INT", {"default": 1, "min": 0, "max": cls.MAX_EMBEDDING_COUNT, "step": 1}),
                "negative_embeddings_count": ("INT", {"default": 3, "min": 0, "max": cls.MAX_EMBEDDING_COUNT, "step": 1}),
            }
        }
        
        for i in range(1, cls.MAX_EMBEDDING_COUNT +1):
            inputs["required"][f"positive_embedding_{i}"] = (["None"] + folder_paths.get_filename_list("embeddings"),)
            inputs["required"][f"pos_weight_{i}"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05})
        for i in range(1, cls.MAX_EMBEDDING_COUNT +1):
            inputs["required"][f"negative_embedding_{i}"] = (["None"] + folder_paths.get_filename_list("embeddings"),)
            inputs["required"][f"neg_weight_{i}"] = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05})
            
        for i in range(1, cls.MAX_EMBEDDING_COUNT +1):
            inputs["required"][f"positive_embedding_{i}_toggle"] = ("BOOLEAN", {"default": True,})
        for i in range(1, cls.MAX_EMBEDDING_COUNT +1):
            inputs["required"][f"negative_embedding_{i}_toggle"] = ("BOOLEAN", {"default": True,})

        inputs["optional"] = {
            "lora_stack": ("LORA_STACK",),
            "Clear embeddings": (["Clear embeddings"], ),
        }
        return inputs

    RETURN_TYPES = ("LORA_STACK",)
    RETURN_NAMES = ("LORA_STACK",)
    FUNCTION = "embedding_stacker"
    CATEGORY = "Efficiency Nodes/Stackers"

    def embedding_stacker(self, positive_embeddings_count, negative_embeddings_count, lora_stack=None, **kwargs):
        loras = []
        
        # POSITIVE EMBEDDING
        pos_embs = []
        if positive_embeddings_count > 0:
            for i in range(1, positive_embeddings_count + 1):
                pos_emb = kwargs.get(f"positive_embedding_{i}")
                pos_weight = round(kwargs.get(f"pos_weight_{i}"), 2)
                toggle = kwargs.get(f"positive_embedding_{i}_toggle")

                if not pos_emb or pos_emb == "None" or pos_weight == 0 or not toggle :
                    continue  # 조건 불만족 시 스킵
                
                pos_embs.append(("POS_EMBEDDING", pos_emb, pos_weight))
        
        # NEGATIVE EMBEDDING
        neg_embs = []
        if negative_embeddings_count > 0:
            for i in range(1, negative_embeddings_count + 1):
                neg_emb = kwargs.get(f"negative_embedding_{i}")
                neg_weight = round(kwargs.get(f"neg_weight_{i}"), 2)
                toggle = kwargs.get(f"negative_embedding_{i}_toggle")

                if not neg_emb or neg_emb == "None" or neg_weight == 0 or not toggle :
                    continue  # 조건 불만족 시 스킵
                
                neg_embs.append(("NEG_EMBEDDING", neg_emb, neg_weight))
        
        # 합치기
        loras = pos_embs + neg_embs
        
        # lora_stack 추가
        if lora_stack is not None:
            loras.extend([l for l in lora_stack if l[0] != "None"])
        
        # print(f"\033[36mlorasEmbedding:{(loras,)}\033[0m") 
        return (loras,)

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return_value = True
        names = ["None"] + folder_paths.get_filename_list("embeddings")

        if kwargs['positive_embeddings_count'] > 0:
            for i in range(1, cls.MAX_EMBEDDING_COUNT +1):                
                name = kwargs[f"positive_embedding_{i}"]
                if not name in names:
                    return_value = f"Embedding not found: {name}"
                    raise Exception(f"\033[30m \033[101mEmbedding Stacker ED: embedding '{name}' is not found\033[0m")
                    break
                    
        if kwargs['negative_embeddings_count'] > 0:
            for i in range(1, cls.MAX_EMBEDDING_COUNT +1):                
                name = kwargs[f"negative_embedding_{i}"]
                if not name in names:
                    return_value = f"Embedding not found: {name}"
                    raise Exception(f"\033[30m \033[101mEmbedding Stacker ED: embedding '{name}' is not found\033[0m")
                    break
        
        return return_value

    @staticmethod
    def embedding_process(lora_stack, positive, negative, positive_refiner, negative_refiner):
        if lora_stack is None:
            return (lora_stack, positive, negative, positive_refiner, negative_refiner)
    
        new_lora_stack = []
        pos = positive
        neg = negative
        pos_refiner = positive_refiner
        neg_refiner = negative_refiner
    
        for entry in lora_stack:
            if entry[0] == "POS_EMBEDDING":
                emb = "embedding:" + os.path.splitext(entry[1])[0]
                if entry[2] != 1:
                    emb = f"({emb}:{entry[2]})"
                pos = f"{positive.rstrip(' ,')}, {emb},"
                positive = pos
                if positive_refiner is not None:
                    pos_refiner = f"{positive_refiner.rstrip(' ,')}, {emb},"
                    positive_refiner = pos_refiner
            elif entry[0] == "NEG_EMBEDDING":
                emb = "embedding:" + os.path.splitext(entry[1])[0]    
                if entry[2] != 1:
                    emb = f"({emb}:{entry[2]})"
                neg = f"{negative.rstrip(' ,')}, {emb},"
                negative = neg
                if negative_refiner is not None:
                    neg_refiner = f"{negative_refiner.rstrip(' ,')}, {emb},"
                    negative_refiner = neg_refiner
            else:
                new_lora_stack.append(entry)
                
        if len(new_lora_stack) == 0:
            new_lora_stack = None
        #print(f"\033[36mpos:{pos}\033[0m")
        #print(f"\033[36mneg:{neg}\033[0m")
        return (new_lora_stack, pos, neg, pos_refiner, neg_refiner)

##############################################################################################################
# Wildcard Encode ED
list_counter_map = {}
class WildcardEncode_ED:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"context": ("RGTHREE_CONTEXT",), },
                    "optional": {     
                                "model": ("MODEL",),
                                "clip": ("CLIP",),
                                "vae": ("VAE",),
                                "positive": ("CONDITIONING",),
                                "negative": ("CONDITIONING",),
                                "latent": ("LATENT",),
                                "images": ("IMAGE",),
                                "signal": (ED_Util.any_typ,),
                    },
                    "hidden": {"unique_id": "UNIQUE_ID"},
                    }

    RETURN_TYPES = ("RGTHREE_CONTEXT", "MODEL", "CLIP", "VAE", "CONDITIONING", "CONDITIONING", "LATENT", "IMAGE", "STRING",)
    RETURN_NAMES = ("CONTEXT", "MODEL", "CLIP", "VAE", "POSITIVE" ,"NEGATIVE", "LATENT", "IMAGE", "TEXT_POS",)
    FUNCTION = "wildcard_encode"
    CATEGORY = "Efficiency Nodes/Prompt"

    def wildcard_encode(self, context=None, signal=None, unique_id=None, **kwargs):
        ctx = new_context_ed(context, **kwargs)  
    
        _, model, clip, vae, positive, negative, latent, images, seed, batch_size, pos_prompt, lora_stack, clip_encoder = context_2_tuple_ed(ctx,["model", "clip", "vae", "positive", "negative", "latent", "images", "seed", "step_refiner", "text_pos_g", "lora_stack", "clip_encoder"])
        
        if pos_prompt:        
            #Process wildcard
            if unique_id not in list_counter_map:
                count = 1
            else:
                count = list_counter_map[unique_id]
            list_counter_map[unique_id] = count + 1
            
            if batch_size > 1:
                seed += count
            
            if not positive:
                model, clip, positive, pos_prompt = wildcard_ED.process(pos_prompt, model, clip, clip_encoder, seed, count)
        
        if lora_stack:
            model, clip = ED_Util.apply_load_lora(lora_stack, model, clip, "Wildcard Encode ED")
            lora_stack = None

        ctx = new_context_ed(ctx, model=model, clip=clip, vae=vae, positive=positive, negative=negative, latent=latent, images=images, seed=seed, text_pos_g=pos_prompt)
        return (ctx, model, clip, vae, positive, negative, latent, images, pos_prompt,)

###############################################################################################################
# Efficient Loader ED    
class EfficientLoader_ED():
    @classmethod
    def INPUT_TYPES(cls):
        paint_mode = {
            "✍️ Txt2Img": 1,
            "🦱 Img2Img": 2,
            "🎨 Inpaint(Ksampler)": 3,
            "🎨 Inpaint(MaskDetailer)": 4,
        }
        inputs = {"required": { "ckpt_name": (["🔌 ext model input"] + folder_paths.get_filename_list("checkpoints"),),
                              "vae_name": (["Baked VAE"] + folder_paths.get_filename_list("vae"),),
                              "clip_skip": ("INT", {"default": -2, "min": -24, "max": 0, "step": 1}),                        
                              "paint_mode": ( list(paint_mode.keys()), {"default": "✍️ Txt2Img"}),
                              "batch_size": ("INT", {"default": 1, "min": 1, "max": 262144}),
                              "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                              "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0}),
                              "steps": ("INT", {"default": 20, "min": 1, "max": 10000, "step": 1}),
                              "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                              "scheduler": (SCHEDULERS,),
                              #"positive": ("STRING", {"default": "","multiline": True, "dynamicPrompts": True}),
                              #"negative": ("STRING", {"default": "", "multiline": True, "dynamicPrompts": True}),
                              "image_width": ("INT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 1}),
                              "image_height": ("INT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 1}),
                              },
                "optional": {
                             "context_opt": ("RGTHREE_CONTEXT",),  
                             "lora_stack": ("LORA_STACK",),
                             "cnet_stack": ("CONTROL_NET_STACK",),
                             "pixels": ("IMAGE",),
                             "mask": ("MASK",),
                             "positive": ("STRING", {"forceInput": True}),                             
                             "negative": ("STRING", {"forceInput": True}),},
                "hidden": { "prompt": "PROMPT",
                            "my_unique_id": "UNIQUE_ID",
                            "extra_pnginfo": "EXTRA_PNGINFO",}
                }
        return inputs

    RETURN_TYPES = ("RGTHREE_CONTEXT", "MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "IMAGE", "CLIP", "DEPENDENCIES",)
    RETURN_NAMES = ("CONTEXT", "MODEL", "POSITIVE", "NEGATIVE", "LATENT", "IMAGE", "CLIP", "DEPENDENCIES",)
    OUTPUT_IS_LIST = (False, False, False, False, True, False, False, False,)
    FUNCTION = "efficientloader_ed"
    CATEGORY = "Efficiency Nodes/Loaders"
        
    def efficientloader_ed(self, ckpt_name, vae_name, clip_skip, paint_mode, batch_size, 
                        seed, cfg, steps, sampler_name, scheduler, image_width, image_height,
                        context_opt=None, lora_stack=None, cnet_stack=None, pixels=None, mask=None, positive="", negative="",
                        refiner_name="None", positive_refiner=None, negative_refiner=None, ascore=None, prompt=None,
                        my_unique_id=None, extra_pnginfo=None, loader_type="regular"):
        
        global loaded_objects
        
        # Clean globally stored objects
        globals_cleanup(prompt)
        list_counter_map.clear()
        
        # Strip comments
        positive_prompt = ED_Util.strip_comments(positive)
        negative_prompt = ED_Util.strip_comments(negative)

        # extract ext models from context
        model_opt, clip_opt, vae_name, cfg, sampler_name, scheduler, ref_image, ref_mask, lora_stack = self.extract_model_context(context_opt, ckpt_name, vae_name, cfg, sampler_name, scheduler, pixels, mask, lora_stack)
        _, lora_pipe = context_2_tuple_ed(context_opt, ["lora_pipe"])

        # Embedding stacker process
        lora_stack, positive_prompt, negative_prompt, positive_refiner, negative_refiner = Embedding_Stacker_ED.embedding_process(lora_stack, positive_prompt, negative_prompt, positive_refiner, negative_refiner)     

        # GET PROPERTIES #  
        properties = self.get_properties(extra_pnginfo, my_unique_id, prompt)
        
        # Model, clip, vae, lora_params 
        model, clip, vae, lora_stack, lora_params, is_flux_model = \
            self.load_model_clip_vae(properties, ckpt_name, vae_name, clip_skip, lora_stack, model_opt, clip_opt, prompt, my_unique_id) 

        #################### PROMPT ENCODING #####################
        
        #Encode prompt
        clip_encoder = None
        
        if not is_flux_model and (properties['token_normalization'] != "none" or properties['weight_interpretation'] != "comfy"):            
            print(f"\033[34mEfficient Loader ED : Use CLIP Text Encode Advanced  - token normalization : {properties['token_normalization']}, weight interpretation : {properties['weight_interpretation']}\033[0m")
            clip_encoder = BNK_EncoderWrapper(properties['token_normalization'], properties['weight_interpretation'])

        negative_encoded = BNK_EncoderWrapper.imp_encode(negative_prompt, clip, clip_encoder)
        
        if is_flux_model or not properties['wildcard_node_exist'] or cnet_stack or not properties['use_latent_rebatch'] or batch_size == 1 or properties['use_apply_lora']:
            model, clip, positive_encoded, positive_prompt = wildcard_ED.process(positive_prompt, model, clip, clip_encoder, seed)
            
        else:
            positive_encoded = None

        # 【XY V2】此时 positive_prompt 已完成与普通 ED 路径相同的通配符处理。
        xy_raw_positive = positive_prompt
        xy_raw_negative = negative_prompt

        #################### LATENT PROCESSING ####################
        #✍️ Txt2Img         
        if paint_mode == "✍️ Txt2Img":
            # Create Empty Latent
            if is_flux_model == 2:                
                samples_latent = NODES["EmptySD3LatentImage"]().generate(image_width, image_height, batch_size)[0]
            else:
                samples_latent = nodes.EmptyLatentImage().generate(image_width, image_height, batch_size)[0]
                
        else:
            if pixels is None:
                raise Exception("Efficient Loader ED: Img2Img or inpaint mode requires an image.\n\n\n\n\n\n")

            #VAE Encode
            if is_flux_model == 2 and paint_mode != "🎨 Inpaint(MaskDetailer)":
                image_width, image_height = ED_Util.get_image_size(ref_image)
                latent_t = NODES["EmptySD3LatentImage"]().generate(image_width, image_height, batch_size)[0]
            else:
                image_width, image_height = ED_Util.get_image_size(pixels)
                latent_t = ED_Util.vae_encode(vae, pixels, properties['tiled_vae_encode'])
            
            # 🎨 Inpaint
            if paint_mode == "🎨 Inpaint(Ksampler)":
                if  mask is None:
                    raise Exception("Efficient Loader ED: Inpaint mode requires an mask.\n\n\n\n\n\n")
                if not positive_encoded:
                    model, clip, positive_encoded, positive_prompt = wildcard_ED.process(positive_prompt, model, clip, clip_encoder, seed)
                    
                positive_encoded, negative_encoded, latent_t = nodes.InpaintModelConditioning().encode(positive_encoded, negative_encoded, pixels, vae, mask)
                
            elif paint_mode == "🎨 Inpaint(MaskDetailer)":
                if  mask is None:
                    raise Exception("Efficient Loader ED: inpaint mode requires an mask.\n\n\n\n\n\n")

            #RepeatLatentBatch
            samples_latent = nodes.RepeatLatentBatch().repeat(latent_t, batch_size)[0]            
            
            # change image_width and image_height widget from image size
            PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "image_width", "type": "text", "data": image_width})
            PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "image_height", "type": "text", "data": image_height})
        
        # LatentRebatch -> List
        if not properties['ignore_batch_size'] or (properties['use_latent_rebatch'] and paint_mode != "🎨 Inpaint(MaskDetailer)" and not properties['use_apply_lora']):
            latent_rebatch = LatentRebatch()
            if hasattr(latent_rebatch, "execute"):
                latent_list = latent_rebatch.execute((samples_latent,), (1,))[0]
            else:
                latent_list = latent_rebatch.rebatch((samples_latent,), (1,))[0]

        else:
            latent_list = []
            latent_list.append(samples_latent)

        if positive_encoded:
            # Apply ControlNet and Regional Stack if given
            model, positive_encoded, negative_encoded = ED_Reg.apply_controlnet_region(cnet_stack, positive_encoded, negative_encoded, model, clip, seed, clip_encoder)
        
        # Data for XY Plot
        refiner_clip = refiner_clip_skip = None
        dependencies = (vae_name, ckpt_name, clip, clip_skip, refiner_name, refiner_clip, refiner_clip_skip,
                        positive_prompt, negative_prompt, properties['token_normalization'], properties['weight_interpretation'], ascore,
                        image_width, image_height, lora_params, cnet_stack)
                
        context = new_context_ed(None, model=model, clip=clip, vae=vae, positive=positive_encoded, negative=negative_encoded, 
                latent=samples_latent, images=pixels, seed=seed, steps=steps, step_refiner=batch_size, cfg=cfg, ckpt_name=ckpt_name, sampler=sampler_name, scheduler=scheduler, clip_width=image_width, clip_height=image_height, text_pos_g=positive_prompt, text_neg_g=negative_prompt, mask=mask, lora_stack=lora_stack, clip_encoder=clip_encoder,
                lora_pipe=lora_pipe, xy_raw_positive=xy_raw_positive, xy_raw_negative=xy_raw_negative,
                cnet_stack=cnet_stack)

        return (context, model, positive_encoded, negative_encoded, latent_list, pixels, clip, dependencies,)

    @classmethod
    def VALIDATE_INPUTS(cls, **kwargs):
        return_value = True
        names = ["🔌 ext model input"] + folder_paths.get_filename_list("checkpoints")

        name = kwargs["ckpt_name"]

        if not name in names:
            return_value = f"Checkpoint not found: {name}"
            raise Exception(f"\033[30m \033[101mEfficient Loader ED : checkpoint '{name}' is not found\033[0m")

        return return_value

    @staticmethod
    def get_properties(extra_pnginfo, my_unique_id, prompt):
        properties = {
            "tiled_vae_encode": False,
            "use_latent_rebatch": True,
            "use_apply_lora": False,
            "token_normalization": "none",
            "weight_interpretation": "comfy",
            "wildcard_node_exist": False,
            "ignore_batch_size": True
        }
        
        if extra_pnginfo and "workflow" in extra_pnginfo:
            workflow = extra_pnginfo["workflow"]

            for node in workflow["nodes"]:
                if node["id"] == int(my_unique_id):
                    properties['tiled_vae_encode'] = node["properties"]["Use tiled VAE encode"]
                    if properties['use_latent_rebatch']:
                        properties['use_latent_rebatch'] = node["properties"]["Use Latent Rebatch"]
                    properties['token_normalization'] = node["properties"]["Token normalization"]
                    properties['weight_interpretation'] = node["properties"]["Weight interpretation"]

                if node["type"] == "Wildcard Encode 💬ED" and node["mode"] == 0:
                    properties['wildcard_node_exist'] = True
                    if not properties['use_apply_lora']:
                        if node["properties"]["Turn on Apply Lora"] == True:
                            print(f"\033[36mWildcard Encode ED: Turn on Apply Lora, loading Lora is pending.\033[0m")
                            properties['use_apply_lora'] = True

                if node["type"] == "KSampler (Efficient) 💬ED":
                    if node["mode"] != 0:
                        properties['use_latent_rebatch'] = False

                if node["type"] == "Refiner Script 💬ED" and node["mode"] == 0:
                    if ED_Util.get_widget_value(prompt, node, "ignore_batch_size") == True:
                        properties['use_latent_rebatch'] = False
                    else:
                        properties['ignore_batch_size'] = False

        return properties

    @staticmethod
    def load_model_clip_vae(properties, ckpt_name, vae_name, clip_skip, lora_stack, model_opt, clip_opt, prompt, my_unique_id):
        # Retrieve cache numbers
        vae_cache, ckpt_cache, lora_cache, refn_cache = get_cache_numbers("Efficient Loader")

        global loaded_objects
        lora_params = None
        is_flux_model = 0
        
        if lora_stack:
            lora_params = []
            lora_params.extend(lora_stack)
        
        if model_opt is not None:            
            loaded_objects["ckpt"] = []
            loaded_objects["lora"] = []
            model = model_opt
            clip =clip_opt
            loaded_objects["ckpt"].append(("using ext model input", None, None, None, [my_unique_id]))
            
            if vae_name != "Baked VAE":
                vae = load_vae(vae_name, my_unique_id, cache=vae_cache, cache_overwrite=True)
            else:
                Exception("Efficient Loader ED: Baked VAE is None \n\n\n\n\n\n")
                
            ###print_loaded_objects_entries()
            print_loaded_objects_entries(my_unique_id, prompt)
            
            ### lora apply when using model_opt !!After print_loaded_objects_entries()!!
            if lora_stack and not properties['use_apply_lora']:
                model, clip = ED_Util.apply_load_lora(lora_stack, model, clip)
                lora_stack = None
                

        elif "anima" in ckpt_name.lower() and "unet" in ckpt_name.lower():
            loaded_objects["lora"] = []
            # ==========================================
            # Check checkpoint cache
            # ==========================================
            cache_entry = None

            for entry in loaded_objects["ckpt"]:
                if entry[0] == ckpt_name:
                    cache_entry = entry
                    break

            if cache_entry is not None:
                # Cache HIT
                _, model, clip, _, ids = cache_entry

                cache_full = ckpt_cache and len([
                    entry for entry in loaded_objects["ckpt"]
                    if my_unique_id in entry[-1]
                ]) >= ckpt_cache

                if cache_full:
                    clear_cache(my_unique_id, ckpt_cache, "ckpt")
                elif my_unique_id not in ids:
                    ids.append(my_unique_id)

                print(f"[ED] Anima UNET Cache HIT: {ckpt_name}")

            else:
                # Cache MISS
                print(f"[ED] Anima UNET Cache MISS: {ckpt_name}")

                if os.path.isabs(ckpt_name):
                    ckpt_path = ckpt_name
                else:
                    ckpt_path = folder_paths.get_full_path("checkpoints", ckpt_name)

                model = comfy.sd.load_diffusion_model(ckpt_path, model_options={})
                clip = NODES['CLIPLoader']().load_clip("qwen_3_06b_base.safetensors", type="stable_diffusion", device="default")[0]

                # ==========================================
                # Save checkpoint cache
                # ==========================================
                if ckpt_cache:
                    cache_list = [
                        entry for entry in loaded_objects["ckpt"]
                        if my_unique_id in entry[-1]
                    ]

                    if len(cache_list) < ckpt_cache:
                        loaded_objects["ckpt"].append((ckpt_name, model, clip, None, [my_unique_id]))

                    else:
                        clear_cache(my_unique_id, ckpt_cache, "ckpt")

                        if True:
                            for e in loaded_objects["ckpt"]:
                                if my_unique_id in e[-1]:
                                    e[-1].remove(my_unique_id)

                                    if not e[-1]:
                                        loaded_objects["ckpt"].remove(e)

                                    break

                            loaded_objects["ckpt"].append((ckpt_name, model, clip, None, [my_unique_id]))

            # ==========================================
            # Load VAE
            # ==========================================
            if vae_name != "Baked VAE":
                vae = load_vae(vae_name, my_unique_id, cache=vae_cache, cache_overwrite=True)
            else:
                raise Exception("Efficient Loader ED: Baked VAE is None")

            # ==========================================
            # Print loaded objects
            # ==========================================
            print_loaded_objects_entries(my_unique_id, prompt)

            # ==========================================
            # Apply LoRA
            # ==========================================
            if lora_stack and not properties['use_apply_lora']:
                model, clip = ED_Util.apply_load_lora(lora_stack, model, clip)
                lora_stack = None
        
        else:            
            if lora_stack and not properties['use_apply_lora']:   
                # Load LoRa(s)
                model, clip = load_lora(lora_params, ckpt_name, my_unique_id, cache=lora_cache, ckpt_cache=ckpt_cache, cache_overwrite=True)
                lora_stack = None
                
                if vae_name == "Baked VAE":
                    vae = get_bvae_by_ckpt_name(ckpt_name)                

            else:
                loaded_objects["lora"] = []
                model, clip, vae = load_checkpoint(ckpt_name, my_unique_id, cache=ckpt_cache, cache_overwrite=True)           
                
            # Check for custom VAE
            if vae_name != "Baked VAE":
                 vae = load_vae(vae_name, my_unique_id, cache=vae_cache, cache_overwrite=True)
            
            ###print_loaded_objects_entries()
            print_loaded_objects_entries(my_unique_id, prompt)        
        
        modle_type = None
        if hasattr(model, "model"):
            modle_type = model.model.__class__.__name__

        if modle_type == "Flux":
            print(f"\r{message('Efficient Loader ED :')}\033[38;5;173m model type is {modle_type}, ignore clip skip\033[0m")
            is_flux_model = 1

        elif clip_skip == 0:
            print(f"\r{message('Efficient Loader ED :')}\033[38;5;173m clip skip is 0, ignore clip skip\033[0m")
            # is_flux_model = 1

        else:
            clip = nodes.CLIPSetLastLayer().set_last_layer(clip, clip_skip)[0]
            print(f"Clip skip: {clip_skip}")
            is_flux_model = 0
           
        return model, clip, vae, lora_stack, lora_params, is_flux_model

    @staticmethod
    def extract_model_context(context_opt, ckpt_name, vae_name, cfg, sampler_name, scheduler, image, mask, lora_stack):
        model_opt, clip_opt = None, None
        ref_image, ref_mask = image, mask
        if context_opt and ckpt_name == "🔌 ext model input":
            _, model_opt, clip_opt, t_image, t_mask, t_lora_stack = context_2_tuple_ed(context_opt, ["model", "clip", "images", "mask", "lora_stack"])
            ref_image = t_image if t_image is not None else ref_image
            ref_mask = t_mask if t_mask is not None else ref_mask
            lora_stack = t_lora_stack if t_lora_stack is not None else lora_stack

        return model_opt, clip_opt, vae_name, cfg, sampler_name, scheduler, ref_image, ref_mask, lora_stack

#####################################################################################################
# Load Image ED
prompt_blacklist_ed = set([
    'filename_prefix', 'file'
])

class LoadImage_ED(nodes.LoadImage):
    UPSCALE_METHODS = ["🚫 Do not upscale", "nearest-exact", "bilinear", "area", "bicubic", "lanczos"] + ["upscale_models/"+x for x in folder_paths.get_filename_list("upscale_models")]    
    PROPORTION_METHODS = ["disabled", "0.5x", "1.5x", "2x", "3x", "4x", "based on width", "based on height", "disabled & crop center"]
    
    @classmethod
    def INPUT_TYPES(s):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        return {"required": {
                              "image": (sorted(files), {"image_upload": True}),
                              "upscale_method": (s.UPSCALE_METHODS,),
                              "width": ("INT", {"default": 1024, "min": 0, "max": nodes.MAX_RESOLUTION, "step": 1}),
                              "height": ("INT", {"default": 1024, "min": 0, "max": nodes.MAX_RESOLUTION, "step": 1}),
                              "keep_proportions": (s.PROPORTION_METHODS,),},
                    "hidden": { "my_unique_id": "UNIQUE_ID",}
                    }
    CATEGORY = "Efficiency Nodes/Image"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "INT", "STRING", "STRING", "STRING",)
    RETURN_NAMES = ("IMAGE", "MASK", "PROMPT_TEXT", "SEED", "SELECTED_LORAS", "ALL_LORAS", "INFO",)
    DESCRIPTION = (
        "打开/上传图片并读取其元数据：SEED（本次实际 seed，INT）、SELECTED_LORAS"
        "（被随机选中的 LoRA 与强度，name: strength 每行一条）、ALL_LORAS（全部 LoRA "
        "与强度）、INFO（原始 INFO 文本或自动汇总）。优先读取 Save Image 🔔ED 写入的 "
        "ed_seed / ed_selected_loras / ed_all_loras / ed_lora_info；缺失时回退解析 "
        "A1111 parameters 的 Seed 与 <lora:...> 标签、Selector INFO 的 Selected 段，"
        "以及图片内嵌 API prompt 的 LoRA 行（仅源强度）。原有 IMAGE / MASK / "
        "PROMPT_TEXT 输出保持不变。"
    )
    FUNCTION = "load_image"

    def load_image(self, image, upscale_method, width, height, keep_proportions, my_unique_id):        
        output_image, output_mask = super().load_image(image)
        image_width, image_height = ED_Util.get_image_size(output_image)
        text = self.get_prompt(image)
        lora_meta = self.get_lora_metadata(image)

        if "not upscale" not in upscale_method:
            if "upscale_models" in upscale_method:
                upscaler = ED_Util.load_upscale_model(upscale_method.split("/", 1)[-1])
                output_image = ImageUpscaleWithModel().upscale(upscaler, output_image)[0]
                upscale_method = "lanczos"

            width, height = self.calculate_dimensions(width, height, keep_proportions, image_width, image_height)
            crop = "center" if keep_proportions == "disabled & crop center" else "disabled"

            self.send_feedback(my_unique_id, width, height)

            output_image = nodes.ImageScale().upscale(output_image, upscale_method, width, height, crop)[0] 
            if output_mask is not None:
                output_mask = self.upscale_mask(output_mask, upscale_method, width, height, crop)

        return (
            output_image, output_mask, text,
            int(lora_meta.get("seed", -1)),
            str(lora_meta.get("selected_loras", "")),
            str(lora_meta.get("all_loras", "")),
            str(lora_meta.get("lora_info", "")),
        )

    @staticmethod
    def get_lora_metadata(image):
        """Read LoRA metadata from an opened/saved image file.

        Primary keys (written by Save Image 🔔ED): ed_seed / ed_selected_loras /
        ed_all_loras / ed_lora_info.  Fallbacks: A1111 ``parameters`` Seed and
        ``<lora:name:weight>`` tags, Selector INFO ``Selected (...)`` section,
        and LoRA rows embedded in the API ``prompt`` (source strengths only).
        """
        image_path = folder_paths.get_annotated_filepath(image)
        info = {}
        try:
            with Image.open(image_path) as img:
                info = dict(getattr(img, "info", {}) or {})
        except Exception as error:
            print(f"[ED-META] could not read image metadata from {image_path}: {error}")
        return resolve_lora_image_metadata(info)

    @staticmethod
    def calculate_dimensions(width, height, keep_proportions, original_width, original_height):
        scale_factors = {"0.5x":0.5, "1.5x": 1.5, "2x": 2, "3x": 3, "4x": 4}

        if keep_proportions in {"based on width", "based on height"}:
            width = original_width if width == 0 else width
            height = original_height if height == 0 else height
            ratio = (width / original_width) if keep_proportions == "based on width" else (height / original_height)
            return round(original_width * ratio), round(original_height * ratio)

        elif keep_proportions in scale_factors:
            factor = scale_factors[keep_proportions]
            return int(original_width * factor), int(original_height * factor)

        return width, height

    @staticmethod
    def send_feedback(unique_id, width, height):
        feedback = PromptServer.instance.send_sync
        feedback("ed-node-feedback", {"node_id": unique_id, "widget_name": "width", "type": "text", "data": width})
        feedback("ed-node-feedback", {"node_id": unique_id, "widget_name": "height", "type": "text", "data": height})

    @staticmethod
    def upscale_mask(mask, method, width, height, crop):
        method = "bicubic" if method == "lanczos" else method
        mask = mask.unsqueeze(1)
        mask = comfy.utils.common_upscale(mask, width, height, method, crop)
        return mask.squeeze(1)

    @classmethod
    def IS_CHANGED(s, image,  **kwargs):
        image_path = folder_paths.get_annotated_filepath(image)
        m = hashlib.sha256()
        with open(image_path, 'rb') as f:
            m.update(f.read())
        return m.digest().hex()

    @classmethod
    def VALIDATE_INPUTS(s, image,  **kwargs):
        if not folder_paths.exists_annotated_filepath(image):
            return "Invalid image file: {}".format(image)

        return True

    @staticmethod
    def get_prompt(image):
        image_path = folder_paths.get_annotated_filepath(image)
        img = Image.open(image_path)
        info = img.info

        positive = ""
        negative = ""
        text = ""
        prompt_dicts = {}
        node_inputs = {}

        def get_node_inputs(x):
            if x in node_inputs:
                return node_inputs[x]
            else:
                node_inputs[x] = None

                obj = NODES.get(x, None)
                if obj is not None:
                    input_types = obj.INPUT_TYPES()
                    node_inputs[x] = input_types
                    return input_types
                else:
                    return None

        if not isinstance(info, dict):
            text = "There is no prompt information within the image."
        
        elif 'prompt' in info:
            prompt = json.loads(info['prompt'])
            for k, v in prompt.items():
                input_types = get_node_inputs(v['class_type'])
                if input_types is not None and 'required' in input_types:
                    inputs = input_types['required'].copy()
                    if 'optional' in input_types:
                        inputs.update(input_types['optional'])

                    for name, value in inputs.items():
                        if name in prompt_blacklist_ed:
                            continue
                        
                        if value[0] == 'STRING' and name in v['inputs'] and not isinstance(v['inputs'][name], list):
                            prompt_dicts[f"{k}.{name.strip()}"] = (v['class_type'], v['inputs'][name])
                        if value[0] == 'INT' and name in v['inputs'] and name.lower() == 'seed':
                            prompt_dicts[f"{k}.{name.strip()}"] = (v['class_type'], v['inputs'][name])

            for k, v in prompt_dicts.items():
                if type(v[1]) is str and ',' in v[1]:
                    text += f"{k} [{v[0]}] ==> {v[1]}\n"
                elif type(v[1]) is int:
                    text += f"{k} [{v[0]}] ==> {v[1]}\n"
            #positive = prompt_dicts.get(positive_id.strip(), "")
            #negative = prompt_dicts.get(negative_id.strip(), "")

        elif 'exif' in info:
            try:
                text = info['exif'].decode('utf-16')  # 자동으로 LE/BE 판단
            except UnicodeDecodeError:
                try:
                    text = info['exif'].decode('utf-8')  # 백업 디코딩
                except UnicodeDecodeError:
                    text = "There is no prompt information within the image."
            
            # 영어 알파벳이 처음 등장하는 위치 찾기
            match = re.search(r'[a-zA-Z]', text)
            if match:
                text = text[match.start():]  # 첫 번째 영어 문자가 나온 위치부터 출력
                text = text.replace("\n","\n\n") + ("\n")
            else:
                text = "There is no prompt information within the image."

        else:
            text = "There is no prompt information within the image."
        
        return text


# Save Image ED
class LoadImageInfo_ED(nodes.LoadImage):
    """Standalone image import node that also reads saved LoRA/generation metadata."""

    @classmethod
    def INPUT_TYPES(s):
        input_dir = folder_paths.get_input_directory()
        files = [f for f in os.listdir(input_dir) if os.path.isfile(os.path.join(input_dir, f))]
        files = folder_paths.filter_files_content_types(files, ["image"])
        return {"required": {
            "image": (sorted(files), {"image_upload": True}),
        }}

    CATEGORY = "Efficiency Nodes/Image"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "INT", "STRING", "STRING")
    RETURN_NAMES = ("IMAGE", "MASK", "INFO", "SEED", "SELECTED_LORAS", "ALL_LORAS")
    FUNCTION = "load_image_info"
    DESCRIPTION = (
        "打开/上传图片并读取图像信息（元数据）：输出 IMAGE、MASK、INFO（完整报告或自动汇总）、"
        "SEED（本次实际 seed，INT，未知为 -1）、SELECTED_LORAS（被随机选中的 LoRA 与强度，"
        "name: strength 每行一条）、ALL_LORAS（全部 LoRA 与强度）。优先读取 Save Image 🔔ED "
        "写入的 ed_seed / ed_selected_loras / ed_all_loras / ed_lora_info；缺失时回退解析 "
        "A1111 parameters 的 Seed、<lora:...> 标签与 Lora hashes，Selector INFO 的 Selected 段，"
        "以及图片内嵌 API prompt 的 LoRA 行（仅源强度）。"
    )

    def load_image_info(self, image):
        output_image, output_mask = nodes.LoadImage().load_image(image)
        image_path = folder_paths.get_annotated_filepath(image)
        info = {}
        try:
            with Image.open(image_path) as img:
                info = dict(getattr(img, "info", {}) or {})
        except Exception as error:
            print(f"[ED-META] Load Image with LoRA Info could not read {image_path}: {error}")
        meta = resolve_lora_image_metadata(info)
        print(
            f"[ED-META] Load Image with LoRA Info: seed={meta.get('seed')} "
            f"selected={len([x for x in str(meta.get('selected_loras') or '').splitlines() if x.strip()])} "
            f"all={len([x for x in str(meta.get('all_loras') or '').splitlines() if x.strip()])}"
        )
        return (
            output_image,
            output_mask,
            str(meta.get("lora_info") or ""),
            int(meta.get("seed", -1)),
            str(meta.get("selected_loras") or ""),
            str(meta.get("all_loras") or ""),
        )


class SaveImage_ED(nodes.SaveImage):
    @classmethod
    def INPUT_TYPES(s):
        return {"required": { },
                    "optional": {
                        "context_opt": ("RGTHREE_CONTEXT",),
                        "image_opt": ("IMAGE",),
                        "filename_prefix": ("STRING", {
                            "default": "ComfyUI",
                            "tooltip": "文件名前缀（只填文件名部分；支持 %date:yyyy-MM-dd% 等占位符）。"
                                       "旧版把目录也写在这里的存档（如 %date:yyyy-MM-dd%/%date:MM-dd%）"
                                       "在 output_folder 留空时会自动拆分为目录 + 文件名。",
                        }),
                        "used_seed": ("STRING", {
                            "default": "-1",
                            "tooltip": "ED 元数据 seed 文本（ed_seed，-1/空 = 不写入）。建议连接 LoRA Random Selector ED 的 SEED（STRING）；"
                                       "兼容旧版数字或数字字符串。A1111/Civitai 的 Seed 优先自动取工作流采样器 seed；无采样器时回退到本值。",
                        }),
                        "output_folder": ("STRING", {
                            "default": "",
                            "tooltip": "保存子文件夹（位于 ComfyUI output 目录下；留空 = 根目录；支持 %date:yyyy-MM-dd% 等占位符）。",
                        }),
                        "lora_pipe": ("ED_LORA_PIPE",),
                        "selected_loras": ("STRING", {"default": "", "forceInput": True,
                            "tooltip": "被随机选中的 LoRA 与强度（name: strength 每行一条），写 ed_selected_loras。"
                                       "建议连接 LoRA Random Selector ED 的 SELECTED 输出。"}),
                        "info": ("STRING", {"default": "", "forceInput": True,
                            "tooltip": "完整 INFO 文本（Selector / Normalizer），写 ed_lora_info。"}),
                        "positive_prompt": ("STRING", {"default": "", "forceInput": True,
                            "tooltip": "可选覆盖：写入 Civitai/A1111 parameters 的正向提示词；不接时自动从 prompt 图解析。"}),
                        "negative_prompt": ("STRING", {"default": "", "forceInput": True,
                            "tooltip": "可选覆盖：反向提示词；不接时自动从 prompt 图解析。"}),
                        "model_name": ("STRING", {"default": "", "forceInput": True,
                            "tooltip": "可选覆盖：模型文件名（Civitai Model / Model hash / 资源识别用）；不接时自动从加载器解析。"}),
                    },
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
                }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "save_images"
    OUTPUT_NODE = True
    CATEGORY = "Efficiency Nodes/Image"
    DESCRIPTION = (
        "保存图像到输出目录（RGTHREE_CONTEXT 或 IMAGE 输入），并同时把保存的 IMAGE 从输出口透传"
        "给下游节点（预览 / 二次保存 / 后处理）。output_folder 与 filename_prefix 分离；"
        "可选元数据输入写入 PNG 文本块 ed_seed / ed_selected_loras / ed_all_loras / ed_lora_info。"
        "同时自动从执行中的 prompt 图提取提示词、Steps、CFG、Sampler、Scheduler、Seed、模型与 LoRA 行，"
        "生成 Civitai 可自动识别的 A1111 parameters（含 Model hash、Lora hashes、Hashes），"
        "可选 positive_prompt / negative_prompt / model_name 覆盖自动解析结果。"
    )

    @staticmethod
    def resolve_output_target(filename_prefix, output_folder):
        """Return ``(folder, filename)`` separated, expanding ``%date:...%`` tokens.

        Legacy values with ``/`` in ``filename_prefix`` and empty ``output_folder``
        are split into folder + filename so old saved workflows keep the same path.
        When ``output_folder`` is set, directory parts inside ``filename_prefix``
        are dropped (filename stays a plain name).
        """
        folder = str(output_folder or "").strip().replace("\\", "/").strip("/")
        name = str(filename_prefix or "ComfyUI").strip().replace("\\", "/")
        if not folder and "/" in name:
            folder, name = name.rsplit("/", 1)
        elif "/" in name:
            name = name.rsplit("/", 1)[-1]
        if not name:
            name = "ComfyUI"
        folder = expand_ed_date_tokens(folder)
        name = expand_ed_date_tokens(name)
        return folder.strip("/"), name.strip("/")

    def save_images(self, context_opt=None, image_opt=None, filename_prefix="ComfyUI",
                    used_seed="-1", output_folder="", lora_pipe=None, selected_loras=None,
                    info=None, positive_prompt=None, negative_prompt=None, model_name=None,
                    prompt=None, extra_pnginfo=None, unique_id=None):
        images = None

        if context_opt is not None:
            _, images = context_2_tuple_ed(context_opt, ["images"])
        if image_opt is not None:
            images = image_opt

        if images is None:
            return { "ui": { "images": list() }, "result": (None,) }

        seed_value = parse_seed(used_seed)
        PromptServer.instance.send_sync("ed-node-feedback", {"node_id": unique_id, "widget_name": "play_sound", "type": "sound", "data": "play_sound"})

        height = int(images[0].shape[0])
        width = int(images[0].shape[1])
        folder, filename_prefix = self.resolve_output_target(filename_prefix, output_folder)
        combined_prefix = f"{folder}/{filename_prefix}" if folder else filename_prefix
        full_output_folder, filename, counter, subfolder, filename_prefix = folder_paths.get_save_image_path(
            combined_prefix, self.output_dir, width, height
        )

        # LoRA rows: prefer the connected effective pipe; None lets extraction
        # pick only the Power Loader chain feeding the saved image.
        if lora_pipe is not None:
            pipe_rows = extract_pipe_lora_rows(lora_pipe)
        else:
            pipe_rows = None

        # Auto extract sampler / prompt / model info for Civitai A1111 parameters.
        overrides = {
            "positive": positive_prompt,
            "negative": negative_prompt,
            "model_name": model_name,
        }
        generation = extract_civitai_generation_info(
            prompt, extra_pnginfo, save_node_id=unique_id,
            lora_rows=pipe_rows, overrides=overrides,
        )
        lora_rows = list(generation.get("lora_rows") or [])
        all_loras_text = "\n".join(format_lora_metadata_lines(lora_rows)) if lora_rows else ""
        civitai_has_info = bool(
            generation.get("found_sampler")
            or generation.get("positive")
            or generation.get("negative")
            or generation.get("model_name")
            or generation.get("steps") is not None
            or generation.get("cfg") is not None
            or generation.get("seed") is not None
        )
        ed_has_input = bool(
            seed_value >= 0
            or (selected_loras or "").strip()
            or (info or "").strip()
            or lora_pipe is not None
        )
        parameters_text = None
        if civitai_has_info or ed_has_input:
            parameters_text = build_civitai_parameters(
                generation, width, height, fallback_seed=seed_value
            )
            print(
                f"[ED-CIVITAI] seed={generation.get('seed')} steps={generation.get('steps')} "
                f"cfg={generation.get('cfg')} sampler={generation.get('sampler')} "
                f"scheduler={generation.get('scheduler')} model={generation.get('model_name')} "
                f"loras={len(lora_rows)} found_sampler={generation.get('found_sampler')}"
            )

        extra_chunks, has_metadata = build_lora_metadata(
            seed=seed_value,
            selected_loras=selected_loras or "",
            lora_pipe=lora_pipe,
            all_loras_text=all_loras_text,
            info=info or "",
            width=width,
            height=height,
            parameters_text=parameters_text,
        )
        if has_metadata:
            print(
                "[ED-META] Save Image metadata chunks: "
                + ", ".join(sorted(extra_chunks.keys()))
            )
            print(
                f"[ED-META] Save Image path folder='{folder}' filename_prefix='{filename_prefix}' "
                f"subfolder='{subfolder}'"
            )
        results = list()
        for batch_number, image in enumerate(images):
            i = 255. * image.cpu().numpy()
            img = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
            metadata = None
            if not args.disable_metadata:
                metadata = PngInfo()
                if prompt is not None:
                    metadata.add_text("prompt", json.dumps(prompt))
                if extra_pnginfo is not None:
                    for key in extra_pnginfo:
                        metadata.add_text(key, json.dumps(extra_pnginfo[key]))
                for key, value in extra_chunks.items():
                    metadata.add_text(key, value)
            filename_with_batch_num = filename.replace("%batch_num%", str(batch_number))
            file = f"{filename_with_batch_num}_{counter:05}_.png"
            img.save(
                os.path.join(full_output_folder, file),
                pnginfo=metadata,
                compress_level=self.compress_level,
            )
            results.append({
                "filename": file,
                "subfolder": subfolder,
                "type": self.type,
            })
            counter += 1

        return { "ui": { "images": results }, "result": (images,) }

###############################################################################################################
# Control Net Script ED
# class Control_Net_Script_ED:
    # @classmethod
    # def INPUT_TYPES(cls):
        # return {"required": {"control_net": ("CONTROL_NET",),
                             # "image": ("IMAGE",),
                             # "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                             # "start_percent": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                             # "end_percent": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001})},
                # "optional": {"cnet_stack": ("CONTROL_NET_STACK",),
                                   # "script": ("SCRIPT",)},
                # }

    # RETURN_TYPES = ("SCRIPT",)
    # RETURN_NAMES = ("SCRIPT",)
    # FUNCTION = "control_net_script_ed"
    # CATEGORY = "Efficiency Nodes/Scripts"

    # def control_net_script_ed(self, control_net, image, strength, start_percent, end_percent, cnet_stack=None, script=None):
        # script = script or {}        
        # # If control_net_stack is None, initialize as an empty list        
        # cnet_stack = [] if cnet_stack is None else cnet_stack

        # # Extend the control_net_stack with the new tuple
        # cnet_stack.extend([(control_net, image, strength, start_percent, end_percent)])
        # script["control_net"] = (cnet_stack)
        # return (script,)

##############################################################################################################
# Ext Model Input 💬ED
class ExtModelInput_ED():    
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                            "model": ("MODEL",),
                            "clip": ("CLIP",),},

                    "optional": {
                            "lora_stack": ("LORA_STACK",),
                            "lora_pipe": ("ED_LORA_PIPE",),
                            "ref_image": ("IMAGE",),
                            "ref_mask": ("MASK",)}
                    }
    CATEGORY = "Efficiency Nodes/Loaders"
    RETURN_TYPES = ("RGTHREE_CONTEXT",)
    RETURN_NAMES = ("CONTEXT",)
    FUNCTION = "ext_model_input"

    def ext_model_input(self, model, clip, lora_stack=None, lora_pipe=None, ref_image=None, ref_mask=None, ):
        context = new_context_ed(
            None, model=model, clip=clip, images=ref_image, mask=ref_mask,
            lora_stack=lora_stack, lora_pipe=lora_pipe,
        )
        return (context,) 


##############################################################################################################
# Refiner Script ED
class Refiner_Script_ED:
    SET_SEED_CFG_SAMPLER = {
        "from context": 1,
        "from node only": 2,
    }
    
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                            "set_seed_cfg_sampler": (list(cls.SET_SEED_CFG_SAMPLER.keys()), {"default": "from context"}),
                            "add_noise": (["enable", "disable"], ),                           
                            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                            "steps": ("INT", {"default": 30, "min": 1, "max": 10000}),
                            "cfg": ("FLOAT", {"default": 2.0, "min": 0.0, "max": 100.0}),
                            "sampler_name": (comfy.samplers.KSampler.SAMPLERS, {"default": "dpmpp_sde"}),
                            "scheduler": (SCHEDULERS, {"default": "karras"}),
                            "denoise": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.01}),
                            "start_at_step": ("INT", {"default": 17, "min": 0, "max": 10000}),
                            "end_at_step": ("INT", {"default": 100, "min": 0, "max": 10000}),
                            "ignore_batch_size": ("BOOLEAN", {"default": True}),
                            "do_refine_only": ("BOOLEAN", {"default": True}),
                        },
                "optional": {"refiner_model_opt": ("MODEL",),
                            "refiner_clip_opt": ("CLIP",),
                            "refiner_vae_opt": ("VAE",),
                            "lora_stack": ("LORA_STACK",),
                            },
                "hidden": {"my_unique_id": "UNIQUE_ID",},}
    RETURN_TYPES = ("SCRIPT",)
    RETURN_NAMES = ("SCRIPT",)
    FUNCTION = "refiner_script_ed"
    CATEGORY = "Efficiency Nodes/Scripts"

    def refiner_script_ed(self, set_seed_cfg_sampler, add_noise, seed, steps, cfg, sampler_name, scheduler, denoise, start_at_step, end_at_step, ignore_batch_size, do_refine_only, refiner_model_opt=None, refiner_clip_opt=None, refiner_vae_opt=None, lora_stack=None, my_unique_id=None):
        script = {}
        
        if refiner_model_opt:
            if refiner_clip_opt is None or refiner_vae_opt is None:
                raise Exception("Refiner Script ED: refiner_clip and refiner_vae are required.\n\n\n\n\n\n")

        if set_seed_cfg_sampler == "from context":
            seed = None
        
        refiner_script = (refiner_model_opt, refiner_clip_opt, refiner_vae_opt, add_noise, seed, steps, cfg, sampler_name, scheduler, denoise, start_at_step, end_at_step, ignore_batch_size, lora_stack, do_refine_only)
            #print(f"\033[38;5;173mRefiner Script ED: Refiner script loading. steps:{steps}, start step:{start_at_step}, end step:{end_at_step}\033[0m")
        script["refiner_script"] = refiner_script
        
        return (script,)

##############################################################################################################
#Reginal scripts process
class ED_Reg:
    @staticmethod
    def apply_controlnet_region(cnet_stack, positive_encoded, negative_encoded, model=None, clip=None, seed=0, clip_encoder=None):
        if cnet_stack:
            for control_net_tuple in cnet_stack:
                if str(control_net_tuple[-1]) == "Region_Stack":
                    model, positive_encoded = ED_Reg.process_region_stack(control_net_tuple, positive_encoded, model, clip, seed, clip_encoder)

            for control_net_tuple in cnet_stack:
                if str(control_net_tuple[-1]) != "Region_Stack":
                    print(f"\r{message('Efficiency Nodes ED:')}\033[38;5;173m apply control net stack.\033[0m")
                    
                    control_net, image, strength, start_percent, end_percent = control_net_tuple
                    positive_encoded, negative_encoded = nodes.ControlNetApplyAdvanced().apply_controlnet(positive_encoded, negative_encoded, control_net, image, strength, start_percent, end_percent)
        
        return (model, positive_encoded, negative_encoded)

    @staticmethod
    def process_region_stack(control_net_tuple, base_positive, model, clip, seed, clip_encoder):
        region_script, global_prompt_weight, width, height, _ = control_net_tuple
        print(f"\r{message('Efficiency Nodes ED:')}\033[38;5;173m apply regional stack - script count : {len(region_script)}\033[0m")
        
        processd_positive, regions = ED_Reg.process_region_script(region_script, base_positive, model, clip, seed, clip_encoder)
        
        flattened_regions = ED_Reg.attention_couple_regions(regions)
        
        if 'AttentionCouple' not in NODES:
            ED_Util.try_install_custom_node('A8R8 ComfyUI Nodes', 'https://github.com/ramyma/A8R8_ComfyUI_nodes')

        model = NODES['AttentionCouple']().attention_couple(model, global_prompt_weight, 
            base_positive, height, width, flattened_regions)[0]

        return (model, processd_positive)

    @staticmethod
    def process_region_script(region_script, base_positive, model, clip, seed, clip_encoder):
        regions = []
        for region_tuple in region_script:
            mask, prompt, condition_strength, set_conditon_area, region_weight, lora_stack = region_tuple

            _, _, reg_positive, prompt = wildcard_ED.process(prompt, model, clip, clip_encoder, seed)
            hooks = ED_Reg.process_script_lora_stack(lora_stack)
            base_positive = NODES['ConditioningSetPropertiesAndCombine']().set_properties(base_positive, reg_positive, condition_strength, set_conditon_area, mask, hooks, None)[0]
            regions.extend([{"cond": reg_positive, "mask": mask, "weight": region_weight}])

        return (base_positive, regions)

    @staticmethod
    def process_script_lora_stack (lora_stack):
        hooks = None
        if lora_stack:
            lora_params = []
            lora_count = 0
            lora_params.extend(lora_stack)
            print(f"\r{message('Regional Script ED:')} create LoRA hook -")

            for lora in lora_params:
                lora_name, strength_model, strength_clip = lora
                lora_count += 1
                lora_model_info = f"{os.path.splitext(os.path.basename(lora_name))[0]}({round(strength_model, 2)},{round(strength_clip, 2)})"
                print(f"  [{lora_count}] lora(mod,clip): {lora_model_info}")
                hooks = NODES['CreateHookLora']().create_hook(lora_name, strength_model, strength_clip, hooks)[0]

        return hooks

    @staticmethod
    def attention_couple_regions (regions):
        flattened_regions = reduce(
            lambda acc, region: acc + region
            if isinstance(region, list)
            else acc + [region]
            if region
            else acc,
            regions,
            [],
        )        
        return flattened_regions

##############################################################################################################
# REGIONAL NODES
##############################################################################################################
# Regional Stacker - Main
class Regional_Stacker_ED:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                            "region_script": ("REGION_SCRIPT",),
                            "global_prompt_weight": ("FLOAT",{"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.1, "tooltip": "Base prompt strength.", }, ),
                            "width": ("INT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 1}),
                            "height": ("INT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 1}),},
                            #"empty image": (["Create empty image"],),},
                    }

    RETURN_TYPES = ("CONTROL_NET_STACK",)
    RETURN_NAMES = ("CNET_STACK",)
    FUNCTION = "regional_stacker"
    CATEGORY = "Efficiency Nodes/Stackers"

    def regional_stacker(self, region_script, global_prompt_weight, width, height):
        # Extend the control_net_stack with the new tuple
        cnet_stack = []
        cnet_stack.extend([(region_script, global_prompt_weight, width, height, "Region_Stack")])
        return (cnet_stack,) 

# Regional Processor - Main
class Regional_Processor_ED:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
                            "model": ("MODEL",),
                            "clip": ("CLIP",),
                            "base_positive": ("CONDITIONING",),
                            "region_script": ("REGION_SCRIPT",),
                            "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                            "global_prompt_weight": ("FLOAT",{"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.1, "tooltip": "Base prompt strength.", }, ),
                            "width": ("INT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 1}),
                            "height": ("INT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 1}),
                            "empty image": (["Creates empty image"], ), },
                    }

    RETURN_TYPES = ("MODEL", "CONDITIONING",)
    RETURN_NAMES = ("MODEL", "POSITIVE",)
    FUNCTION = "regional_processor"
    CATEGORY = "Efficiency Nodes/Stackers"

    def regional_processor(self, model, clip, base_positive, region_script, seed, global_prompt_weight, width, height, **kwargs):
        # Extend the control_net_stack with the new tuple
        cnet_stack = []
        cnet_stack.extend([(region_script, global_prompt_weight, width, height, "Region_Stack")])            
        model, base_positive, _ = ED_Reg.apply_controlnet_region(cnet_stack, base_positive, None, model, clip, seed, None)

        return (model, base_positive)

# Regional Script -Sub
class Regional_Script_ED():
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                            "url": ("STRING", {"default": "None", "multiline": False}),
                            "prompt": ("STRING", {"multiline": True, "dynamicPrompts": False}),
                            "Select to add Wildcard": (["Select the Wildcard to add to the text"],),
                            "condition_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01}),
                            "set_conditon_area": (["default", "mask bounds"],),
                            "region_weight": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 1.0, "step": 0.01},),},
                    "optional": {
                            "region_script": ("REGION_SCRIPT", ),
                            "image": ("IMAGE",),
                            "mask": ("MASK",),
                            "lora_stack": ("LORA_STACK",),},
                    }

    RETURN_TYPES = ("REGION_SCRIPT", "IMAGE",)
    RETURN_NAMES = ("REGION_SCRIPT", "MASK_IMAGE",)
    FUNCTION = "regional_script"
    CATEGORY = "Efficiency Nodes/Scripts"

    def regional_script(self, prompt, condition_strength, set_conditon_area, region_weight, region_script=None, image=None, mask=None, lora_stack=None, **kwargs):
        region_script = [] if region_script is None else region_script
        mask_image = None
        prompt = ED_Util.strip_comments(prompt)
        
        if mask is not None:            
            mask_image = NODES['MaskToImage']().mask_to_image(mask)[0]
            region_script.extend([(mask, prompt, condition_strength, set_conditon_area, region_weight, lora_stack)])

        return (region_script, mask_image)

##############################################################################################################
# Int Holder ED
class Int_Holder_ED:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": { },
            "optional": {
                    "int_opt": ("INT", {"forceInput": True}),
                    "output_int": ("INT", {"default": 0, "min": 0, "max": sys.maxsize, "step": 1}),
            },
            "hidden": {"my_unique_id": "UNIQUE_ID",},
        }

    FUNCTION = "store_value"
    RETURN_TYPES = ("INT", )
    RETURN_NAMES = ("INT",)
    OUTPUT_NODE = True
    CATEGORY = "Efficiency Nodes/Simple Eval"    

    def store_value(self, int_opt=None, output_int=0, my_unique_id=None):
        if int_opt:
            PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "output_int", "type": "text", "data": int_opt})            
            output_int = int_opt
            
        PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "", "type": "title", "data": output_int})
        return (output_int,)

##############################################################################################################
# Context To BasicPipe
class ContextToBasicPipe:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"context": ("RGTHREE_CONTEXT",),},
                }

    RETURN_TYPES = ("BASIC_PIPE", )
    RETURN_NAMES = ("BASIC_PIPE", )
    FUNCTION = "context_to_basic_pipe"

    CATEGORY = "Efficiency Nodes/Misc"

    def context_to_basic_pipe(self, context):
        _, model, clip, vae, positive, negative = context_2_tuple_ed(context,["model", "clip", "vae", "positive", "negative"])
        pipe = (model, clip, vae, positive, negative)
        return (pipe, )

# Context To DetailerPipe
class ContextToDetailerPipe:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {"context": ("RGTHREE_CONTEXT",),
                             "bbox_detector": ("BBOX_DETECTOR", ),
                             "wildcard": ("STRING", {"multiline": True, "dynamicPrompts": False}),
                             "Select to add LoRA": (["Select the LoRA to add to the text"] + folder_paths.get_filename_list("loras"),),
                             "Select to add Wildcard": (["Select the Wildcard to add to the text"],),
                             },
                "optional": {
                    "sam_model_opt": ("SAM_MODEL", ),
                    "segm_detector_opt": ("SEGM_DETECTOR",),
                    "detailer_hook": ("DETAILER_HOOK",),
                    },
                }

    RETURN_TYPES = ("DETAILER_PIPE",)
    RETURN_NAMES = ("DETAILER_PIPE",)
    FUNCTION = "context_to_detailer_pipe"

    CATEGORY = "Efficiency Nodes/Misc"

    def context_to_detailer_pipe(self, *args, **kwargs):
        ctx = kwargs['context']
        bbox_detector = kwargs['bbox_detector']
        wildcard = kwargs['wildcard']
        sam_model_opt = kwargs.get('sam_model_opt', None)
        segm_detector_opt = kwargs.get('segm_detector_opt', None)
        detailer_hook = kwargs.get('detailer_hook', None)

        _, model, clip, vae, positive, negative = context_2_tuple_ed(ctx,["model", "clip", "vae", "positive", "negative"])
        pipe = model, clip, vae, positive, negative, wildcard, bbox_detector, segm_detector_opt, sam_model_opt, detailer_hook, None, None, None, None
        return (pipe,)

##############################################################################################################
# Get Booru Tag
get_booru_tag_id = 0
get_booru_tag_text_b = ""

class GetBooruTag_ED():
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "url": ("STRING", {"default": "None", "multiline": False}),                
            },
            "optional": {                
                #"text_a": ("STRING", {"multiline": True, "dynamicPrompts": False}),
                "text_a": ("STRING", {"forceInput": True}),
                "text_b": ("STRING", {"multiline": True, "dynamicPrompts": False}),
                #"text_c": ("STRING", {"multiline": True, "dynamicPrompts": False}),
                "text_c": ("STRING", {"forceInput": True}),
                "Select to add Wildcard": (["Select the Wildcard to add to the text"], ),
                "Group tags by category": (["Group tags by category"], ),
            },
            "hidden": {"my_unique_id": "UNIQUE_ID",},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("STRING",)
    FUNCTION = 'get_prompt'
    CATEGORY = 'Efficiency Nodes/Prompt'

    def get_prompt(self, url, text_a="", text_b="", text_c="", my_unique_id=None, **kwargs):
        global get_booru_tag_id, get_booru_tag_text_b
        get_booru_tag_id = my_unique_id
        get_booru_tag_text_b = text_b

        #strip commet
        text_a = ED_Util.strip_comments(text_a)
        text_b = ED_Util.strip_comments(text_b)
        text_c = ED_Util.strip_comments(text_c)

        strip = " ,\n"
        out_text = ""
        if text_a != "":
            out_text = f"{text_a.lstrip(strip).rstrip(strip)},\n\n"
        if text_b != "":
            out_text += f"{text_b.lstrip(strip).rstrip(strip)},\n\n"
        if text_c != "":
            out_text += f"{text_c.lstrip(strip).rstrip(strip)}"

        out_text = f"{out_text.rstrip(strip)}"
        
        return (out_text,)

##############################################################################################################
# Simple text
class SimpleText_ED():
    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {                              
                "text": ("STRING", {"multiline": True, "dynamicPrompts": False}),
            },
            "optional": {                
                "text_a": ("STRING", {"forceInput": True})
            }
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("STRING",)
    FUNCTION = 'get_text'
    CATEGORY = 'Efficiency Nodes/Prompt'

    def get_text(self, text, text_a=""):
        #strip commet
        text = ED_Util.strip_comments(text)
        text_a = ED_Util.strip_comments(text_a)

        out_text = ""
        strip = " ,\n"
        if text_a != "":
            out_text = f"{text_a.lstrip(strip).rstrip(strip)},\n\n"
        out_text += f"{text.lstrip(strip).rstrip(strip)}"
        
        return (out_text,)

##############################################################################################################
# TIPO Script ED

class TIPOScript_ED:
    @classmethod
    def INPUT_TYPES(s):
        if 'TIPO' in NODES:
            import kgen.models as tipo_models
            MODEL_NAME_LIST = [
                f"{model_name} | {file}".strip("_")
                for model_name, ggufs in tipo_models.tipo_model_list
                for file in ggufs
            ] + [i[0] for i in tipo_models.tipo_model_list]
        else:
            MODEL_NAME_LIST = ['KBlueLeaf/TIPO-500M-ft | TIPO-500M-ft-F16.gguf']

        return {"required": {
                        "context": ("RGTHREE_CONTEXT",),
                        #"tags": ("STRING", {"default": "", "multiline": True}),
                        "tipo_model": (MODEL_NAME_LIST, {"default": MODEL_NAME_LIST[0]}),
                        "format": ("STRING", {"default": """<|special|>, 
<|characters|>, <|copyrights|>, 
<|artist|>, 

<|general|>,

<|extended|>.

<|quality|>, <|meta|>, <|rating|>""", "multiline": True, },),
                    "temperature": ("FLOAT", {"default": 0.5, "step": 0.01}),
                    "top_p": ("FLOAT", {"default": 0.95, "step": 0.01}),
                    "min_p": ("FLOAT", {"default": 0.05, "step": 0.01}),
                    "top_k": ("INT", {"default": 80}),
                    "tag_length": (["very_short", "short", "long", "very_long"], {"default": "long"},),
                    "nl_length": (["very_short", "short", "long", "very_long"], {"default": "long"},),
                    "device": (["cpu", "cuda"], {"default": "cuda"}),
                },
                "optional": {
                        "positive_opt": ("CONDITIONING",),
                        "nl_prompt": ("STRING", {"default": "", "multiline": True}),
                        "ban_tags": ("STRING", {"default": "", "multiline": True}),
                    },
                }

    RETURN_TYPES = ("RGTHREE_CONTEXT", "CONDITIONING", "STRING", "STRING", "STRING", "STRING",)
    RETURN_NAMES = ("CONTEXT", "POSITIVE", "PROMPT", "USER_PROMPT", "UNFORMATTED_PROMPT", "UNFORMATTED_USER_PROMPT",)
    FUNCTION = "tipo_process"
    CATEGORY = 'Efficiency Nodes/Prompt'

    def tipo_process(self, context, tipo_model, tag_length, nl_length, format, temperature, top_p, min_p, top_k, device, positive_opt=None, nl_prompt = "", ban_tags = ""):
        # Unpack context
        _, clip, seed, width, height, positive_prompt, clip_encoder = context_2_tuple_ed(context, ["clip", "seed", "clip_width", "clip_height", "text_pos_g", "clip_encoder"])
        
        if 'TIPO' not in NODES:
            ED_Util.try_install_custom_node('z-tipo-extension', 'https://github.com/KohakuBlueleaf/z-tipo-extension')
        
        out_string = NODES['TIPO']().execute(tipo_model, positive_prompt, nl_prompt, width, height, seed, tag_length, nl_length, ban_tags, format, temperature, top_p, min_p, top_k, device)
        
        positive_encoded = BNK_EncoderWrapper.imp_encode(out_string[0], clip, clip_encoder)
        context = new_context_ed(context, positive=positive_encoded, text_pos_g=out_string[0])        
        
        return context, positive_encoded, out_string[0], out_string[1], out_string[2], out_string[3]


##############################################################################################################
# Test ED

# class Test_ED:

    # @classmethod
    # def INPUT_TYPES(s):
        # return {
            # "required": {
                # "model": ("MODEL", {"tooltip": "The diffusion model the LoRA will be applied to."}),
                # "clip": ("CLIP", {"tooltip": "The CLIP model the LoRA will be applied to."}),
                # "lora_name": (folder_paths.get_filename_list("loras"),),
                # "strength_model": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": "How strongly to modify the diffusion model. This value can be negative."}),
                # "strength_clip": ("FLOAT", {"default": 1.0, "min": -100.0, "max": 100.0, "step": 0.01, "tooltip": "How strongly to modify the CLIP model. This value can be negative."}),
                # "lora_name_toggle": ("BOOLEAN", {"default": True,}),
            # }
        # }

    # RETURN_TYPES = ("MODEL", "CLIP")
    # OUTPUT_TOOLTIPS = ("The modified diffusion model.", "The modified CLIP model.")
    # FUNCTION = "load_lora"
    # CATEGORY = "Efficiency Nodes/Prompt"

    # def load_lora(self, model, clip, lora_name, strength_model, strength_clip, on_off):
        # return (model, clip)


##############################################################################################################
# SAMPLER
##############################################################################################################
# KSampler (Efficient) ED
def _ed_core_sample(model, seed, steps, cfg, sampler_name, scheduler, positive, negative,
                    latent_image, denoise=1.0, vae=None, vae_decode="true"):
    """【核心采样】使用 ComfyUI 内置 KSampler，避免依赖旧 Efficiency Nodes。"""
    latent = nodes.KSampler().sample(
        model, seed, steps, cfg, sampler_name, scheduler, positive, negative,
        latent_image, denoise=denoise
    )[0]
    images = None
    if vae is not None and vae_decode != "false":
        images = ED_Util.vae_decode(vae, latent, "tiled" in str(vae_decode))
    return {"result": (model, positive, negative, latent, vae, images), "ui": {}}


def _render_ed_xy_grid(images, x_labels, y_labels, grid_spacing=0):
    """Render one ED XY grid with readable, non-overlapping Y labels."""
    pil_images = [tensor2pil(image) for image in images]
    if not pil_images:
        raise ValueError("ED XY grid has no images")
    cell_w = max(image.width for image in pil_images)
    cell_h = max(image.height for image in pil_images)
    columns = max(1, len(x_labels))
    rows = max(1, len(y_labels))
    spacing = max(0, int(grid_spacing or 0))
    header, label_w = 46, 34
    grid = Image.new(
        "RGB",
        (label_w + columns * cell_w + max(0, columns - 1) * spacing,
         header + rows * cell_h + max(0, rows - 1) * spacing),
        "white",
    )
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()
    for xi, label in enumerate(x_labels):
        x = label_w + xi * (cell_w + spacing) + 6
        draw.text((x, 12), str(label), fill="black", font=font)
    for yi, label in enumerate(y_labels):
        text = str(label)
        bbox = font.getbbox(text)
        text_w = max(1, bbox[2] - bbox[0])
        text_h = max(1, bbox[3] - bbox[1])
        label_img = Image.new("RGBA", (text_w + 8, text_h + 8), (255, 255, 255, 0))
        label_draw = ImageDraw.Draw(label_img)
        label_draw.text((4 - bbox[0], 4 - bbox[1]), text, fill="black", font=font)
        # Negative rotation in PIL is clockwise, so the label follows height.
        label_img = label_img.rotate(-90, expand=True)
        max_label_h = max(1, cell_h - 12)
        if label_img.height > max_label_h:
            scale = max_label_h / label_img.height
            label_img = label_img.resize((max(1, int(label_img.width * scale)), max_label_h))
        label_x = max(0, (label_w - label_img.width) // 2)
        label_y = header + yi * (cell_h + spacing) + max(0, (cell_h - label_img.height) // 2)
        grid.paste(label_img.convert("RGB"), (label_x, label_y), label_img.getchannel("A"))
        for xi in range(columns):
            cell_index = yi * columns + xi
            cell_x = label_w + xi * (cell_w + spacing)
            cell_y = header + yi * (cell_h + spacing)
            grid.paste(pil_images[cell_index].convert("RGB"), (cell_x, cell_y))
    return grid


def _compact_lora_label(label):
    """Compact every LoRA name in an XY label without losing its strength.

    A multi-LoRA axis contains several ``path\\name.safetensors MStr=...``
    fragments.  The old implementation split only on the final ``=``, which
    compacted one fragment at most and left extensions on all preceding names.
    Normalize each fragment independently so Plot and Sweep labels agree.
    """
    text = str(label).replace("/", "\\")
    extensions = r"(?:safetensors|ckpt|pt)"
    # First remove one or more folder segments, then remove a remaining
    # extension-only filename.  The lookahead preserves the MStr/CStr text.
    text = re.sub(
        rf"(?i)(?:[^\\\s,=]+\\)+([^\\\s,=]+?)\.{extensions}(?=\s|=|,|$)",
        r"\1",
        text,
    )
    return re.sub(
        rf"(?i)([^\\\s,=]+?)\.{extensions}(?=\s|=|,|$)", r"\1", text
    )


def _lora_axis_label(axis, fallback):
    """Prefix compact grid labels with the owning XY LoRA mode."""
    if axis is None:
        return fallback
    if isinstance(axis, LegacyOverlayAxisValue):
        prefix = "Plot: "
    elif isinstance(axis, EDLoraAxisValue):
        prefix = "Sweep: "
    else:
        prefix = "LoRA: "
    return prefix + _compact_lora_label(axis.label)


def _xy_output_mode(value):
    """Normalize the XY output selector, including old boolean payloads."""
    if value is True or str(value) == "True":
        return "Plot"
    if value is False or str(value) == "False":
        return "Images"
    mode = str(value or "Images")
    return mode if mode in {"Images", "Plot", "Plot+Image"} else "Images"


def _save_xy_ui(primary, extra, prompt=None, extra_pnginfo=None):
    """Save the selected XY output and optional Plot+Image companion."""
    result_ui = nodes.PreviewImage().save_images(
        primary, prompt=prompt, extra_pnginfo=extra_pnginfo
    )["ui"]
    if extra is not None:
        extra_ui = nodes.PreviewImage().save_images(
            extra, prompt=prompt, extra_pnginfo=extra_pnginfo
        )["ui"]
        result_ui.setdefault("images", []).extend(extra_ui.get("images", []))
    return result_ui


class KSampler_ED():
    SET_SEED_CFG_SAMPLER = {
        "from node to ctx": 1,
        "from context": 2,
        "from node only": 3,
    }

    @classmethod
    def INPUT_TYPES(cls):
        return {"required":
                    {"context": ("RGTHREE_CONTEXT",),
                    "set_seed_cfg_sampler": (list(cls.SET_SEED_CFG_SAMPLER.keys()), {"default": "from context"}),
                    "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                    "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0}),
                    "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                    "scheduler": (SCHEDULERS,),
                    "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),                    
                    },
                "optional": {
                    "guide_size": ("FLOAT", {"default": 512, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                    "guide_size_for": ("BOOLEAN", {"default": True, "label_on": "mask bbox", "label_off": "crop region"}),
                    "max_size": ("FLOAT", {"default": 1216, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                    "feather": ("INT", {"default": 15, "min": 0, "max": 100, "step": 1}),
                    "crop_factor": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10, "step": 0.1}),
                    #"cycle": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
                    "positive_opt": ("CONDITIONING",),
                    "script": ("SCRIPT",),                    
                    #"detailer_hook": ("DETAILER_HOOK",),
                    "preview_method": (["auto", "latent2rgb", "taesd", "vae_decoded_only", "none"],),
                    },
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "my_unique_id": "UNIQUE_ID",},}

    # Appending the plot keeps the first three historical output indexes
    # stable.  A labeled grid has different dimensions from individual cells,
    # so it cannot be merged into OUTPUT_IMAGE's IMAGE batch.
    RETURN_TYPES = ("RGTHREE_CONTEXT", "IMAGE", "INT", "IMAGE",)
    RETURN_NAMES = ("CONTEXT", "OUTPUT_IMAGE", "STEPS_INT", "XY_PLOT_IMAGE",)
    OUTPUT_NODE = True
    FUNCTION = "sample_ed"
    CATEGORY = "Efficiency Nodes/Sampling"

    def sample_ed(self, context, set_seed_cfg_sampler, seed, steps, cfg, sampler_name, scheduler, denoise,  
                  guide_size=512, guide_size_for=True, max_size=1216, feather=15, crop_factor=3,
                  positive_opt=None, script=None, preview_method="auto",
                  prompt=None, extra_pnginfo=None, my_unique_id=None):        

        # Unpack context
        _, model, clip, vae, positive, negative, latent_image, optional_image, batch_size, mask = \
            context_2_tuple_ed(context, ["model", "clip", "vae", "positive", "negative", "latent", "images", "step_refiner", "mask"])
        
        # positive에  guidance 가 있는지 확인하고 있으면 스킵이 안되게 함.
        positive, c_index = self.is_positive_changed(positive, positive_opt)

        if model is None or latent_image is None:
            raise Exception("KSampler (Efficient) ED: model and latent are required.")

        previous_preview_method = global_preview_method()
        properties, vae_decode = self.extract_mask_detailer_settings(extra_pnginfo, my_unique_id)

        # Handle seed, cfg, sampler, scheduler from context or update context
        context, seed, cfg, sampler_name, scheduler = self.handle_seed_cfg_sampler(context, set_seed_cfg_sampler, seed, cfg, sampler_name, scheduler, my_unique_id)

        print(f"\r{message('KSampler (Efficient) ED:')} current seed - {warning(str(seed))}")

        # Handle script if present
        latent_list = None
        script, refiner_script, do_refine_only = self.check_refiner_script(script)

        # 【XY V2】ED 原生 LoRA 扫描在这里终止旧 XY 分支，统一模型和 conditioning 生命周期。
        if script and "ed_lora_sweep_v2" in script:
            if do_refine_only or refiner_script:
                raise ValueError("XY LoRA Sweep ED 暂不支持 Refiner Script，请先关闭精修脚本。")
            if properties['mask_detailer_mode']:
                raise ValueError("XY LoRA Sweep ED 暂不支持 Mask Detailer 模式。")
            if positive_opt is not None:
                raise ValueError("XY LoRA Sweep ED 需要使用 Efficient Loader ED 的原始提示词，请断开 positive_opt。")

            plan = script["ed_lora_sweep_v2"]
            output_images, latent_list = self.sample_lora_sweep_v2(
                context, plan, vae, latent_image, seed, steps, cfg, sampler_name,
                scheduler, denoise, properties['tiled_vae'],
            )
            result_ui = nodes.PreviewImage().save_images(
                output_images, prompt=prompt, extra_pnginfo=extra_pnginfo
            )["ui"]
            set_preview_method(previous_preview_method)
            context = new_context_ed(context, latent=latent_list, images=output_images)
            return {"ui": result_ui, "result": (context, output_images, steps, output_images)}

        # XY Plot bridge: two ED sweep axes are combined here, from the same
        # immutable Power Loader pipe, so each cell applies both LoRAs exactly once.
        if script and "xyplot" in script:
            xy = script["xyplot"]
            x_type, x_values, y_type, y_values = xy[:4]
            ed_types = {"ED_LORA_SWEEP_X", "ED_LORA_SWEEP_Y"}
            if x_type in ed_types or y_type in ed_types:
                output_images, latent_list, plot_image = self.sample_lora_xy_grid_v2(
                    context, xy, vae, latent_image, seed, steps, cfg, sampler_name,
                    scheduler, denoise, properties['tiled_vae'],
                )
                extra_images = plot_image if _xy_output_mode(xy[7] if len(xy) > 7 else True) == "Plot+Image" else None
                result_ui = _save_xy_ui(output_images, extra_images, prompt, extra_pnginfo)
                set_preview_method(previous_preview_method)
                context = new_context_ed(context, latent=latent_list, images=output_images)
                return {"ui": result_ui, "result": (context, output_images, steps, plot_image)}
            if x_type != "Nothing" or y_type != "Nothing":
                output_images, latent_list, plot_image = self.sample_xy_grid_basic(
                    context, xy, vae, latent_image, seed, steps, cfg,
                    sampler_name, scheduler, denoise, properties['tiled_vae'],
                )
                extra_images = plot_image if _xy_output_mode(xy[7] if len(xy) > 7 else True) == "Plot+Image" else None
                result_ui = _save_xy_ui(output_images, extra_images, prompt, extra_pnginfo)
                set_preview_method(previous_preview_method)
                context = new_context_ed(context, latent=latent_list, images=output_images)
                return {"ui": result_ui, "result": (context, output_images, steps, plot_image)}
        
        if do_refine_only:
            latent_list = ED_Util.vae_encode(vae, optional_image, properties['tiled_vae'])

        ###### Mask Detailer ######
        elif properties['mask_detailer_mode']:
            print(f"\r{message('KSampler (Efficient) ED:')}\033[38;5;173m use Mask Detailer(ImpactPack) for inpainting\033[0m")
            set_preview_method(preview_method)
            
            output_images, _, _ = MaskDetailer_ED.mask_sampling(optional_image, mask, model, clip, vae, positive, negative,
                    guide_size, guide_size_for, max_size, properties['mask_mode'],
                    seed, steps, cfg, sampler_name, scheduler, denoise,
                    feather, crop_factor, properties['drop_size'], properties['refiner_ratio'], batch_size, properties['cycle'], 
                    None, properties['inpaint_model'], properties['noise_mask_feather'])

            latent_list = ED_Util.vae_encode(vae, output_images, properties['tiled_vae']) if refiner_script else None
            store_ksampler_results("image", my_unique_id, output_images)
            result_ui = nodes.PreviewImage().save_images(output_images, prompt=prompt, extra_pnginfo=extra_pnginfo)["ui"]

        ###### KSampler (Efficient) ######
        else:
            return_dict = _ed_core_sample(
                model, seed, steps, cfg, sampler_name, scheduler, positive, negative,
                latent_image, denoise=denoise, vae=vae, vae_decode=vae_decode
            )

            _, _, _, latent_list, _, output_images = return_dict["result"]
            result_ui = return_dict["ui"]
            if output_images is not None:
                result_ui = nodes.PreviewImage().save_images(
                    output_images, prompt=prompt, extra_pnginfo=extra_pnginfo
                )["ui"]

        ###### Refiner Script ######
        if refiner_script:            
            output_images = self.apply_refiner_script(context, refiner_script, latent_list or latent_image, preview_method, properties['tiled_vae'])
            
            store_ksampler_results("image", my_unique_id, output_images)
            result_ui = nodes.PreviewImage().save_images(output_images, prompt=prompt, extra_pnginfo=extra_pnginfo)["ui"]        
        
        # RESULT
        set_preview_method(previous_preview_method)
        context = new_context_ed(context, latent=latent_list or latent_image, images=output_images)

        return {"ui": result_ui, "result": (context, output_images, steps, output_images)}

    # <2> 用 ED 的模型加载与提示词编码路径执行每个 LoRA 扫描单元。
    @staticmethod
    def sample_xy_grid_basic(context, xy, vae, latent_image, seed, steps, cfg,
                             sampler_name, scheduler, denoise, tiled_vae):
        """Execute common non-model XY axes from one immutable ED context."""
        x_type, x_values, y_type, y_values = xy[:4]
        x_values = list(x_values or [""]) if x_type != "Nothing" else [""]
        y_values = list(y_values or [""]) if y_type != "Nothing" else [""]
        supported = {"Nothing", "Seeds++ Batch", "Steps", "CFG Scale", "Sampler", "Scheduler", "Denoise"}
        unsupported = {axis for axis in (x_type, y_type) if axis not in supported}
        if unsupported:
            raise ValueError(
                "ED XY Plot currently supports only seed/steps/CFG/sampler/scheduler/denoise axes; "
                f"unsupported axis: {', '.join(sorted(unsupported))}"
            )

        _, model, clip, _, positive, negative, base_latent = context_2_tuple_ed(
            context, ["model", "clip", "vae", "positive", "negative", "latent"]
        )
        if model is None or positive is None or negative is None:
            raise ValueError("ED XY Plot requires model and conditioning from Efficient Loader ED")
        samples = base_latent or latent_image
        if isinstance(samples, dict) and samples.get("samples") is not None:
            samples = dict(samples)
            samples["samples"] = samples["samples"][:1]

        def apply_axis(axis_type, value, state):
            if axis_type == "Seeds++ Batch":
                state["seed"] = int(seed) + int(value)
            elif axis_type == "Steps":
                state["steps"] = max(1, int(value))
            elif axis_type == "CFG Scale":
                state["cfg"] = float(value)
            elif axis_type == "Denoise":
                state["denoise"] = float(value)
            elif axis_type == "Scheduler":
                # XY Plot keeps scheduler values as ``(name, None)`` when
                # there is no sampler axis.  Use the name, never the tuple's
                # repr, or ComfyUI will reject the scheduler contract.
                state["scheduler"] = str(value[0] if isinstance(value, (tuple, list)) else value)
            elif axis_type == "Sampler":
                if isinstance(value, (tuple, list)):
                    state["sampler"] = value[0]
                    if len(value) > 1 and value[1] is not None:
                        state["scheduler"] = value[1]
                else:
                    state["sampler"] = str(value)

        def label(axis_type, value):
            if axis_type == "Nothing":
                return ""
            if isinstance(value, (tuple, list)):
                return f"{axis_type}={value[0]}" + (f", {value[1]}" if len(value) > 1 and value[1] else "")
            return f"{axis_type}={value}"

        print(f"[XY-ED-BASIC] grid x={x_type}:{len(x_values)}, y={y_type}:{len(y_values)}")
        images, latents = [], []
        x_labels = [label(x_type, value) for value in x_values]
        y_labels = [label(y_type, value) for value in y_values]
        for yi, y_value in enumerate(y_values):
            for xi, x_value in enumerate(x_values):
                state = {"seed": int(seed), "steps": int(steps), "cfg": float(cfg),
                         "sampler": sampler_name, "scheduler": scheduler, "denoise": float(denoise)}
                apply_axis(x_type, x_value, state)
                apply_axis(y_type, y_value, state)
                cell_latent = nodes.KSampler().sample(
                    model, state["seed"], state["steps"], state["cfg"],
                    state["sampler"], state["scheduler"], positive, negative,
                    samples, denoise=state["denoise"],
                )[0]
                images.append(ED_Util.vae_decode(vae, cell_latent, tiled_vae))
                latents.append(cell_latent)
                print(
                    f"[XY-ED-BASIC] cell=({yi + 1},{xi + 1}) seed={state['seed']} "
                    f"steps={state['steps']} cfg={state['cfg']:.6g} "
                    f"sampler={state['sampler']} scheduler={state['scheduler']} "
                    f"denoise={state['denoise']:.6g}"
                )
        grid = _render_ed_xy_grid(
            images, x_labels or ["X"], y_labels or ["Y"], xy[4] if len(xy) > 4 else 0
        )
        latent_batch = dict(latents[0])
        latent_batch["samples"] = torch.cat([latent["samples"] for latent in latents], dim=0)
        batch_images = torch.cat(images, dim=0)
        output_mode = _xy_output_mode(xy[7] if len(xy) > 7 else True)
        primary = pil2tensor(grid) if output_mode == "Plot" else batch_images
        plot_image = pil2tensor(grid)
        return primary, latent_batch, plot_image

    @staticmethod
    def _apply_cell_with_normalizer(pipe, cell_stack, config, label):
        """Apply one XY cell stack through the LoRA Weight Normalizer mapping.

        sweep / LoRA Plot overrides are already baked into ``cell_stack``.
        Normalize mode transforms the stack with the Normalizer plan
        (excluded rows: scanned strength x row multiplier; normalized rows:
        min_strength_map / target_weight + rounding) and loads it from the
        raw Power Loader base model.  Blend mode applies excluded rows and
        the merged included LoRA like the Normalizer node.
        """
        plan = build_cell_normalizer_plan(cell_stack, config)
        print(
            f"[XY-ED-NORM] {label} mode={plan['mode']} "
            f"min_map={plan['min_strength_map']:.2f} target={plan['target_weight']:.2f} "
            f"included={len(plan['included_names'])} excluded={len(plan['excluded_names'])} "
            f"factor={plan['factor']:.4f} applied_total={plan['applied_total']:.4f} "
            f"excluded_final={plan['excluded_final_total']:.4f}"
        )
        if plan["mode"] == "normalize":
            effective_stack = normalized_cell_stack(cell_stack, plan)
            print(
                f"[XY-ED-NORM] {label} effective stack: "
                + ", ".join(f"{name}={model:.4g}" for name, model, _clip in effective_stack)
            )
            return ED_Util.apply_load_lora(
                effective_stack, pipe.base_model, pipe.base_clip, label
            )
        # blend：排除行按 原强度×倍率 应用；未排除行合并后以 target 强度应用。
        model_out, clip_out = pipe.base_model, pipe.base_clip
        clip_lookup = {
            str(name).replace("/", "\\").casefold(): float(clip)
            for name, _model, clip in cell_stack or []
        }
        for item in plan["items"]:
            if not item["excluded"]:
                continue
            strength = float(item["applied"])
            if strength == 0.0:
                continue
            lora_name = item["name"]
            clip_strength = clip_lookup.get(item["key"], 0.0)
            if os.path.isabs(str(lora_name)):
                lora = comfy.utils.load_torch_file(str(lora_name), safe_load=True)
                model_out, clip_out = comfy.sd.load_lora_for_models(
                    model_out, clip_out, lora, strength, clip_strength
                )
            else:
                model_out, clip_out = nodes.LoraLoader().load_lora(
                    model_out, clip_out, lora_name, strength, clip_strength
                )
        if plan["blend_rows"]:
            merged = LoRAWeightNormalizerED._blend_loras(plan["blend_rows"])
            if merged:
                model_out, _ = comfy.sd.load_lora_for_models(
                    model_out, None, merged, plan["applied_target_weight"], 0.0
                )
        return model_out, clip_out

    # <2> 用 ED 的模型加载与提示词编码路径执行每个 LoRA 扫描单元。
    @staticmethod
    def sample_lora_sweep_v2(context, plan, vae, latent_image, seed, steps, cfg,
                             sampler_name, scheduler, denoise, tiled_vae):
        if not isinstance(plan, EDLoraSweepPlan):
            raise TypeError("XY LoRA Sweep ED 收到了无效计划，请重新连接 ED 扫描节点。")

        _, raw_positive, raw_negative, clip_encoder, cnet_stack = context_2_tuple_ed(
            context, ["xy_raw_positive", "xy_raw_negative", "clip_encoder", "cnet_stack"]
        )
        _, existing_positive, existing_negative = context_2_tuple_ed(
            context, ["positive", "negative"]
        )
        raw_prompts_available = raw_positive is not None and raw_negative is not None
        if not raw_prompts_available and (existing_positive is None or existing_negative is None):
            raise ValueError(
                "XY LoRA Sweep ED 没有原始提示词，也没有可复用的 positive/negative conditioning；"
                "请连接 Context Big ED 的正负 conditioning，或使用 Efficient Loader ED 的 raw prompt 输出。"
            )
        print(
            f"[XY-ED-CONTEXT] sweep raw_prompts={raw_prompts_available} "
            f"reuse_existing={not raw_prompts_available} pipe={plan.lora_pipe.fingerprint}"
        )

        pipe = plan.lora_pipe
        # ``plan.values`` is the legacy normalized index axis (0..1). The
        # configured first/last strengths live in target specs, so resolve the
        # same actual values used by the XY grid path before applying LoRA.
        axis_values = plan.axis_values()
        images = []
        latents = []
        target_label = os.path.splitext(os.path.basename(plan.target_name))[0]
        print(
            f"[XY-ED-V2] execute target={plan.target_name}, cells={len(plan.values)}, "
            f"base_stack={pipe.fingerprint}, resolved_values="
            f"{[axis.value for axis in axis_values]}"
        )

        normalizer_config = getattr(plan, "normalizer_config", None)
        if normalizer_config:
            print(
                f"[XY-ED-NORM] sweep applying normalizer source=#{normalizer_config.get('source_node')} "
                f"mode={normalizer_config.get('mode')} cells={len(axis_values)}"
            )
        for cell_index, axis_value in enumerate(axis_values, start=1):
            # [1] 每格从 Power Loader 保存的同一基础对象开始，完整栈只应用一次。
            final_stack = plan.stack_for_value(axis_value.value)
            clip_changed = clip_strengths_changed(pipe.stack, final_stack)
            if not raw_prompts_available and clip_changed:
                raise ValueError(
                    "XY LoRA Sweep ED 本次扫描修改了 LoRA CLIP 强度，但 Context Big ED 未提供原始提示词；"
                    "请连接 Efficient Loader ED 的 raw prompt，或改用 Model 轴。"
                )
            final_fingerprint = stack_fingerprint(final_stack)
            cell_label = f"XY LoRA Sweep ED [{cell_index}/{len(plan.values)}]"
            if normalizer_config:
                cell_model, cell_clip = KSampler_ED._apply_cell_with_normalizer(
                    pipe, final_stack, normalizer_config, cell_label
                )
            else:
                cell_model, cell_clip = ED_Util.apply_load_lora(
                    final_stack, pipe.base_model, pipe.base_clip, cell_label,
                )

            # [2] CLIP 发生变化时重编码；Model-only 扫描复用 Context Big 的
            # conditioning，避免非 Efficient Loader 工作流被强制要求 raw prompt。
            if raw_prompts_available:
                cell_positive = BNK_EncoderWrapper.imp_encode(raw_positive, cell_clip, clip_encoder)
                cell_negative = BNK_EncoderWrapper.imp_encode(raw_negative, cell_clip, clip_encoder)
            else:
                cell_positive, cell_negative = existing_positive, existing_negative
                print(
                    f"[XY-ED-CONTEXT] sweep cell={cell_index} "
                    "raw prompts missing; reuse existing conditioning; clip_changed=False"
                )
            if cnet_stack and raw_prompts_available:
                cell_model, cell_positive, cell_negative = ED_Reg.apply_controlnet_region(
                    cnet_stack, cell_positive, cell_negative, cell_model, cell_clip,
                    seed, clip_encoder,
                )
            conditioning_fingerprint = tensor_to_hash(cell_positive[0][0])[:12]

            # [3] 固定 seed、latent 和采样参数，仅允许目标 LoRA 强度发生变化。
            cell_latent = nodes.KSampler().sample(
                cell_model, seed, steps, cfg, sampler_name, scheduler,
                cell_positive, cell_negative, latent_image, denoise=denoise,
            )[0]
            cell_image = ED_Util.vae_decode(vae, cell_latent, tiled_vae)
            latents.append(cell_latent)
            images.append(cell_image)
            print(
                f"[XY-ED-V2] cell={cell_index}, strength={axis_value.label}, "
                f"stack={final_fingerprint}, conditioning={conditioning_fingerprint}, "
                f"applied_count={len(final_stack)}, baseline_match={final_fingerprint == pipe.fingerprint}"
            )

        # [4] 返回带标签的单张横向网格，便于直接核对每个扫描值。
        pil_images = [tensor2pil(image) for image in images]
        header_height = 42
        grid_width = sum(image.width for image in pil_images)
        grid_height = max(image.height for image in pil_images) + header_height
        grid = Image.new("RGB", (grid_width, grid_height), "white")
        draw = ImageDraw.Draw(grid)
        font = ImageFont.load_default()
        offset_x = 0
        for image, axis_value in zip(pil_images, axis_values):
            label = f"{target_label}  {axis_value.label}"
            draw.text((offset_x + 8, 12), label, fill="black", font=font)
            grid.paste(image.convert("RGB"), (offset_x, header_height))
            offset_x += image.width

        latent_batch = dict(latents[0])
        latent_batch["samples"] = torch.cat([latent["samples"] for latent in latents], dim=0)
        return pil2tensor(grid), latent_batch

    @staticmethod
    def sample_lora_xy_grid_v2(context, xy, vae, latent_image, seed, steps, cfg,
                               sampler_name, scheduler, denoise, tiled_vae):
        x_type, x_values, y_type, y_values = xy[:4]
        axis_classes = (EDLoraAxisValue, XYLoraAxisValue, LegacyOverlayAxisValue)
        x_axes = [v for v in (x_values or []) if isinstance(v, axis_classes)]
        y_axes = [v for v in (y_values or []) if isinstance(v, axis_classes)]
        if not x_axes:
            x_axes = [None]
        if not y_axes:
            y_axes = [None]
        source = next((v for v in x_axes + y_axes if v is not None), None)
        if source is None:
            raise ValueError("ED LoRA XY Plot 至少需要一个 Sweep 轴")
        pipe = getattr(source, "plan", None)
        pipe = getattr(pipe, "lora_pipe", None) if pipe is not None else None
        # A legacy workflow may connect only LORA_STACK to LoRA Plot.  Such a
        # plan carries names/ranges but no model objects; execution must use
        # the real immutable pipe exported by Efficient Loader/Power Loader.
        context_pipe = _resolve_ed_lora_pipe(
            context_2_tuple_ed(context, ["lora_pipe"])[1]
        )
        if pipe is None or getattr(pipe, "base_model", None) is None:
            pipe = context_pipe
        if pipe is None:
            raise ValueError(
                "ED LoRA XY Plot 需要连接 Power Lora Loader ED 的 LORA_PIPE；"
                "旧版 LoRA 轴不能从已应用模型反推出可复用的基础栈。"
            )
        _, raw_positive, raw_negative, clip_encoder, cnet_stack = context_2_tuple_ed(
            context, ["xy_raw_positive", "xy_raw_negative", "clip_encoder", "cnet_stack"]
        )
        _, existing_positive, existing_negative = context_2_tuple_ed(
            context, ["positive", "negative"]
        )
        raw_prompts_available = raw_positive is not None and raw_negative is not None
        if not raw_prompts_available and (existing_positive is None or existing_negative is None):
            raise ValueError(
                "ED LoRA XY Plot 没有原始提示词，也没有可复用的 positive/negative conditioning；"
                "请连接 Context Big ED 的正负 conditioning，或使用 Efficient Loader ED 的 raw prompt 输出。"
            )
        legacy_overlay_mode = any(
            isinstance(axis, LegacyOverlayAxisValue)
            for axis in x_axes + y_axes if axis is not None
        )
        normalizer_config = None
        for axis in x_axes + y_axes:
            if axis is None:
                continue
            if isinstance(axis, EDLoraAxisValue):
                axis_cfg = getattr(getattr(axis, "plan", None), "normalizer_config", None)
            else:
                axis_cfg = getattr(axis, "normalizer_config", None)
            if axis_cfg:
                normalizer_config = axis_cfg
                break
        print(
            f"[XY-ED-V2] grid x={len(x_axes)}, y={len(y_axes)}, pipe={pipe.fingerprint}, "
            f"legacy_overlay={legacy_overlay_mode}, apply_normalizer={bool(normalizer_config)}"
        )
        if normalizer_config:
            print(
                f"[XY-ED-NORM] grid applying normalizer source=#{normalizer_config.get('source_node')} "
                f"mode={normalizer_config.get('mode')} grid={len(x_axes)}x{len(y_axes)}"
            )
        _, applied_model, applied_clip = context_2_tuple_ed(context, ["model", "clip"])
        images, latents = [], []
        for yi, y_axis in enumerate(y_axes, 1):
            for xi, x_axis in enumerate(x_axes, 1):
                # Overlay axes intentionally have no immutable Sweep plan.
                # Use a compatibility lookup so legacy post-stack loading
                # reaches its branch instead of failing before composition.
                xp = get_axis_plan(x_axis)
                yp = get_axis_plan(y_axis)
                # ED-native values expose ``.value`` (a normalized override
                # mapping); legacy compatibility values are themselves the
                # partial override object and must not be coerced to their
                # resolved list, otherwise X/Y composition loses the target.
                xv = x_axis.value if isinstance(x_axis, EDLoraAxisValue) else x_axis
                yv = y_axis.value if isinstance(y_axis, EDLoraAxisValue) else y_axis
                sweep_fingerprint = None
                overlay_fingerprint = None
                cell_overlay_mode = legacy_overlay_mode
                if isinstance(x_axis, LegacyOverlayAxisValue) or isinstance(y_axis, LegacyOverlayAxisValue):
                    # Historical LoRA Plot semantics: Power Loader has already
                    # applied its stack to context.model/clip.  Apply only the
                    # selected Plot entries again, preserving duplicate names
                    # intentionally instead of replacing them in the pipe.
                    overlay = {}
                    for axis_value in (xv, yv):
                        if not isinstance(axis_value, LegacyOverlayAxisValue):
                            continue
                        for key, (name, model_value, clip_value) in axis_value.overrides.items():
                            current = overlay.setdefault(key, [name, None, None])
                            if model_value is not None:
                                current[1] = float(model_value)
                            if clip_value is not None:
                                current[2] = float(clip_value)
                    defaults = {
                        str(name).replace("/", "\\").casefold(): (float(model), float(clip))
                        for name, model, clip in pipe.stack
                    }
                    overlay_stack = []
                    for key, (name, model_value, clip_value) in overlay.items():
                        default_model, default_clip = defaults.get(key, (1.0, 1.0))
                        overlay_stack.append((
                            name,
                            default_model if model_value is None else model_value,
                            default_clip if clip_value is None else clip_value,
                        ))
                    # A Plot axis is a deliberate second-layer overlay, but a
                    # mixed grid may also contain a normal ED Sweep axis.
                    sweep_axes = [axis for axis in (x_axis, y_axis)
                                  if isinstance(axis, EDLoraAxisValue)]
                    if normalizer_config:
                        # apply_normalizer=True: rebuild the full Power Loader
                        # stack from the raw base model (including mixed Sweep
                        # overrides), merge the Plot entries on top, then let
                        # the Normalizer mapping run per cell like the Sweep
                        # path instead of layering onto the normalized model.
                        if sweep_axes:
                            sweep_x = x_axis if isinstance(x_axis, EDLoraAxisValue) else None
                            sweep_y = y_axis if isinstance(y_axis, EDLoraAxisValue) else None
                            base_stack = combine_sweep_stacks(
                                pipe, getattr(sweep_x, "plan", None),
                                sweep_x.value if sweep_x is not None else None,
                                getattr(sweep_y, "plan", None),
                                sweep_y.value if sweep_y is not None else None,
                            )
                        else:
                            base_stack = [tuple(item) for item in pipe.stack]
                        merged_stack = []
                        seen_keys = set()
                        for name, model, clip in base_stack:
                            key = normalize_name(name)
                            row = overlay.get(key)
                            if row is None:
                                merged_stack.append((name, float(model), float(clip)))
                            elif key not in seen_keys:
                                seen_keys.add(key)
                                _overlay_name, overlay_model, overlay_clip = row
                                merged_stack.append((
                                    name,
                                    float(model) if overlay_model is None else float(overlay_model),
                                    float(clip) if overlay_clip is None else float(overlay_clip),
                                ))
                        for key, (name, model_value, clip_value) in overlay.items():
                            if key in seen_keys:
                                continue
                            default_model, default_clip = defaults.get(key, (1.0, 1.0))
                            merged_stack.append((
                                name,
                                default_model if model_value is None else float(model_value),
                                default_clip if clip_value is None else float(clip_value),
                            ))
                        final_stack = merged_stack
                        overlay_fingerprint = stack_fingerprint(final_stack)
                        cell_overlay_mode = False
                    else:
                        if sweep_axes:
                            sweep_x = x_axis if isinstance(x_axis, EDLoraAxisValue) else None
                            sweep_y = y_axis if isinstance(y_axis, EDLoraAxisValue) else None
                            sweep_stack = combine_sweep_stacks(
                                pipe, getattr(sweep_x, "plan", None),
                                sweep_x.value if sweep_x is not None else None,
                                getattr(sweep_y, "plan", None),
                                sweep_y.value if sweep_y is not None else None,
                            )
                            base_model, base_clip = ED_Util.apply_load_lora(
                                sweep_stack, pipe.base_model, pipe.base_clip,
                                f"ED Mixed XY Sweep [{yi},{xi}]",
                            )
                            sweep_fingerprint = stack_fingerprint(sweep_stack)
                            print(
                                f"[XY-ED-V2] mixed sweep cell=({yi},{xi}) "
                                f"stack={sweep_fingerprint}"
                            )
                        else:
                            base_model = applied_model or pipe.applied_model or pipe.base_model
                            base_clip = applied_clip or pipe.applied_clip or pipe.base_clip
                        if base_model is None or base_clip is None:
                            raise ValueError("ED legacy LoRA Plot overlay requires applied MODEL/CLIP in context")
                        final_stack = overlay_stack
                        overlay_fingerprint = stack_fingerprint(final_stack)
                        if final_stack:
                            cell_model, cell_clip = ED_Util.apply_load_lora(
                                final_stack, base_model, base_clip,
                                f"ED Legacy LoRA Plot [{yi},{xi}]",
                            )
                        else:
                            # An inactive Plot direction contributes a baseline
                            # cell.  Do not call apply_load_lora([]), whose legacy
                            # helper expects at least one tuple.
                            cell_model, cell_clip = base_model, base_clip
                            print(f"[XY-ED-PLOT] baseline cell=({yi},{xi}) overlay_count=0")
                elif isinstance(x_axis, XYLoraAxisValue) or isinstance(y_axis, XYLoraAxisValue):
                    # Compatibility values already contain partial stack
                    # intent. Apply both axes to one immutable Power Loader
                    # stack, preserving row order and preventing accumulation.
                    final_stack = list(pipe.stack)
                    for axis_value in (xv, yv):
                        if isinstance(axis_value, XYLoraAxisValue):
                            final_stack = merge_partial_stack(axis_value, final_stack)
                    # An ED-native axis may share the grid with a legacy axis.
                    if isinstance(x_axis, EDLoraAxisValue) or isinstance(y_axis, EDLoraAxisValue):
                        final_stack = combine_sweep_stacks(
                            EDLoraPipe(pipe.base_model, pipe.base_clip, pipe.applied_model, pipe.applied_clip, final_stack),
                            xp if isinstance(x_axis, EDLoraAxisValue) else None,
                            xv if isinstance(x_axis, EDLoraAxisValue) else None,
                            yp if isinstance(y_axis, EDLoraAxisValue) else None,
                            yv if isinstance(y_axis, EDLoraAxisValue) else None,
                        )
                else:
                    final_stack = combine_sweep_stacks(pipe, xp, xv, yp, yv)
                if cell_overlay_mode:
                    # Legacy Plot intentionally layers onto the already applied
                    # Power Loader model.  Only a non-zero overlay CLIP value
                    # requires raw text; model-only overlays can reuse Context Big.
                    clip_changed = any(
                        abs(float(item[2])) > 1e-9 for item in final_stack or []
                    )
                else:
                    clip_changed = clip_strengths_changed(pipe.stack, final_stack)
                if not raw_prompts_available and clip_changed:
                    raise ValueError(
                        "ED LoRA XY Plot 本次扫描修改了 LoRA CLIP 强度，但 Context Big ED 未提供原始提示词；"
                        "请连接 Efficient Loader ED 的 raw prompt，或改用 Model 轴。"
                    )
                if not cell_overlay_mode:
                    cell_label = f"ED LoRA XY [{yi},{xi}]"
                    if normalizer_config:
                        cell_model, cell_clip = KSampler_ED._apply_cell_with_normalizer(
                            pipe, final_stack, normalizer_config, cell_label
                        )
                    else:
                        cell_model, cell_clip = ED_Util.apply_load_lora(
                            final_stack, pipe.base_model, pipe.base_clip, cell_label,
                        )
                if raw_prompts_available:
                    cell_positive = BNK_EncoderWrapper.imp_encode(raw_positive, cell_clip, clip_encoder)
                    cell_negative = BNK_EncoderWrapper.imp_encode(raw_negative, cell_clip, clip_encoder)
                else:
                    cell_positive, cell_negative = existing_positive, existing_negative
                    print(
                        f"[XY-ED-CONTEXT] grid cell=({yi},{xi}) "
                        "raw prompts missing; reuse existing conditioning; clip_changed=False"
                    )
                if cnet_stack and raw_prompts_available:
                    cell_model, cell_positive, cell_negative = ED_Reg.apply_controlnet_region(
                        cnet_stack, cell_positive, cell_negative, cell_model, cell_clip, seed, clip_encoder)
                cell_latent = nodes.KSampler().sample(
                    cell_model, seed, steps, cfg, sampler_name, scheduler,
                    cell_positive, cell_negative, latent_image, denoise=denoise,
                )[0]
                latents.append(cell_latent)
                images.append(ED_Util.vae_decode(vae, cell_latent, tiled_vae))
                print(
                    f"[XY-ED-V2] cell=({yi},{xi}) x={getattr(x_axis, 'label', xv)} "
                    f"y={getattr(y_axis, 'label', yv)} stack={stack_fingerprint(final_stack)} "
                    f"mode={'legacy-overlay' if cell_overlay_mode else 'immutable'}"
                    + (f" normalizer=on" if (normalizer_config and not cell_overlay_mode) else "")
                    + (f" sweep_stack={sweep_fingerprint}" if sweep_fingerprint else "")
                    + (f" overlay_stack={overlay_fingerprint}" if overlay_fingerprint else "")
                )
        x_labels = [_lora_axis_label(axis, "X") for axis in x_axes]
        y_labels = [_lora_axis_label(axis, "Y") for axis in y_axes]
        grid = _render_ed_xy_grid(images, x_labels, y_labels, xy[4] if len(xy) > 4 else 0)
        latent_batch = dict(latents[0])
        latent_batch["samples"] = torch.cat([latent["samples"] for latent in latents], dim=0)
        batch_images = torch.cat(images, dim=0)
        output_mode = _xy_output_mode(xy[7] if len(xy) > 7 else True)
        primary = pil2tensor(grid) if output_mode == "Plot" else batch_images
        plot_image = pil2tensor(grid)
        return primary, latent_batch, plot_image

    @staticmethod
    def is_positive_changed(positive, positive_opt):
        c_index = 1000
        if positive_opt:
            positive = positive_opt
            for t in positive:
                if "guidance" in t[1]:
                    c_index += t[1]["guidance"]             
                    break        
        return positive, c_index

    @staticmethod
    def extract_mask_detailer_settings(extra_pnginfo, my_unique_id):
        properties = {
            "mask_detailer_mode": False,
            "drop_size": 5,
            "cycle": 1,
            "inpaint_model": False,
            "noise_mask_feather": 20,
            "mask_mode": True,
            "refiner_ratio": 0.2,
            "tiled_vae": False,
        }
        # API/frontend prompts may omit extra_pnginfo or workflow metadata;
        # keep a concrete decode mode instead of returning an unbound local.
        vae_decode = "true (tiled)" if properties['tiled_vae'] else "true"

        if extra_pnginfo and "workflow" in extra_pnginfo:
            workflow = extra_pnginfo["workflow"]
            for node in workflow.get("nodes", []):
                if node.get("id") == int(my_unique_id):
                    props = node.get("properties") or {}
                    properties['mask_detailer_mode'] = props.get("MaskDetailer mode", False)
                    properties['drop_size'] = int(props.get("(MaskDetailer) drop size", 5))
                    properties['cycle'] = int(props.get("(MaskDetailer) cycle", 1))
                    properties['inpaint_model'] = props.get("(MaskDetailer) inpaint model enable", False)
                    properties['noise_mask_feather'] = int(props.get("(MaskDetailer) noise mask feather", 20))
                    properties['tiled_vae'] = props.get("Use tiled VAE decode", False)
                    vae_decode = "true (tiled)" if properties['tiled_vae'] else "true"
                    return properties , vae_decode

        return properties, vae_decode
        
    @staticmethod
    def handle_seed_cfg_sampler(context, mode, seed, cfg, sampler_name, scheduler, my_unique_id):
        if mode == "from context":
            _, c_seed, c_cfg, c_sampler, c_scheduler = context_2_tuple_ed(context, ["seed", "cfg", "sampler", "scheduler"])
            if c_seed is None:
                raise Exception("KSampler (Efficient) ED: no seed, cfg, sampler, scheduler in the context.")

            seed, cfg, sampler_name, scheduler = c_seed, c_cfg, c_sampler, normalize_scheduler(c_scheduler)

            for key, value in zip(["seed", "cfg", "sampler_name", "scheduler"], [seed, cfg, sampler_name, scheduler]):
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": key, "type": "text", "data": value})

        elif mode == "from node to ctx":
            scheduler = normalize_scheduler(scheduler)
            context = new_context_ed(context, seed=seed, cfg=cfg, sampler=sampler_name, scheduler=scheduler)

        else:
            scheduler = normalize_scheduler(scheduler)

        return context, seed, cfg, sampler_name, scheduler

    @staticmethod
    def check_refiner_script(script):
        refiner_script = None
        do_refine_only = False
        
        if script and "refiner_script" in script:
            refiner_script = script["refiner_script"]
            do_refine_only = refiner_script[-1]
            script = script.copy()
            del script['refiner_script']

        return script, refiner_script, do_refine_only
        
    @staticmethod
    def apply_refiner_script(context, refiner_script, latent_image, preview_method, is_tiled, return_with_leftover_noise=None):

        if refiner_script:
            refiner_model, refiner_clip, refiner_vae, refiner_add_noise, refiner_seed, refiner_steps, refiner_cfg, refiner_sampler_name, refiner_scheduler, refiner_denoise, refiner_start_at_step, refiner_end_at_step, refiner_ignore_batch_size, lora_stack, _ = refiner_script

            # Unpack context
            _, model, clip, vae, positive, negative, seed, cfg, sampler, scheduler, positive_prompt, negative_prompt, clip_encoder = \
            context_2_tuple_ed(context, ["model", "clip", "vae", "positive", "negative", "seed", "cfg", "sampler", "scheduler", "text_pos_g", "text_neg_g", "clip_encoder"])
            
            if not refiner_model:
                refiner_model = model
                refiner_clip = clip
                refiner_vae = vae
                
                if lora_stack:
                    model, clip = ED_Util.apply_load_lora(lora_stack, refiner_model, refiner_clip, "KSampler (Efficient) ED [Refiner Script]")
                
                refiner_positive = positive
                refiner_negative = negative

            else:                
                if lora_stack:
                    model, clip = ED_Util.apply_load_lora(lora_stack, refiner_model, refiner_clip, "KSampler (Efficient) ED [Refiner Script]")
                
                refiner_positive = BNK_EncoderWrapper.imp_encode(positive_prompt, refiner_clip, clip_encoder)
                refiner_negative = BNK_EncoderWrapper.imp_encode(negative_prompt, refiner_clip, clip_encoder)
            
            if not refiner_seed:
                refiner_seed = seed
                refiner_cfg =cfg
                refiner_sampler_name = sampler
                refiner_scheduler = scheduler                
            
            if refiner_ignore_batch_size:
                latent_image = nodes.LatentFromBatch().frombatch(latent_image, 0, 1)[0]
            
            print(f"\r{message('KSampler (Efficient) ED:')}\033[38;5;173m running refiner script. start step:{refiner_start_at_step}, steps:{refiner_steps}, cfg:{refiner_cfg}\033[0m")
            
            set_preview_method(preview_method)
            latent_image = nodes.KSamplerAdvanced().sample(refiner_model, refiner_add_noise, refiner_seed, refiner_steps, 
                            refiner_cfg, refiner_sampler_name, refiner_scheduler, refiner_positive, refiner_negative, latent_image, 
                            refiner_start_at_step, refiner_end_at_step, return_with_leftover_noise, refiner_denoise)[0]

            refiner_images = ED_Util.vae_decode(refiner_vae, latent_image, is_tiled)

        return refiner_images

##############################################################################################################
# KSamplerTEXT ED #for BackGround Make  
class KSamplerTEXT_ED():
    @classmethod
    def INPUT_TYPES(cls):
        return {"required":
                    {"context": ("RGTHREE_CONTEXT",),
                    "set_seed_cfg_sampler": (list(KSampler_ED.SET_SEED_CFG_SAMPLER.keys()), {"default": "from context"}),
                    "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                    "cfg": ("FLOAT", {"default": 7.0, "min": 0.0, "max": 100.0}),
                    "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                    "scheduler": (SCHEDULERS,),
                    "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                    "preview_method": (["auto", "latent2rgb", "taesd", "vae_decoded_only", "none"],),
                    "vae_decode": (["true", "true (tiled)", "false"],),
                    "positive": ("STRING", {"default": "","multiline": True}),
                    "negative": ("STRING", {"default": "", "multiline": True}),
                    },
                #"optional": {
                    #"script": ("SCRIPT",),},
                "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "my_unique_id": "UNIQUE_ID",},
                }

    RETURN_TYPES = ("RGTHREE_CONTEXT", "IMAGE",)
    RETURN_NAMES = ("CONTEXT", "OUTPUT_IMAGE",)
    OUTPUT_NODE = True
    FUNCTION = "backgroundmake_ed"
    CATEGORY = "Efficiency Nodes/Sampling"

    def backgroundmake_ed(self, context, set_seed_cfg_sampler, seed, steps, cfg, sampler_name, scheduler, preview_method,
            vae_decode, positive=None, negative=None, denoise=1.0, refiner_denoise=1.0, 
            prompt=None, extra_pnginfo=None, my_unique_id=None,
            script=None, add_noise=None, start_at_step=None, end_at_step=None,
            return_with_leftover_noise=None, sampler_type="regular"):

        _, model, clip, vae, optional_latent, optional_image, c_seed, c_cfg, c_sampler, c_scheduler = context_2_tuple_ed(context,["model", "clip", "vae", "latent", "images", "seed", "cfg", "sampler", "scheduler"])
        
        if model is None:
            raise Exception("KSampler TEXT ED: model is None. \n\n\n\n\n\n")                
        if optional_latent is None:
            raise Exception("KSampler TEXT ED requires 'Latent' for sampling.\n\n\n\n\n\n")        

        if set_seed_cfg_sampler == "from context":
            if c_seed is None:
                raise Exception("KSampler TEXT (Eff.) 💬ED: no seed, cfg, sampler, scheduler in the context.\n\n\n\n\n\n")
            else:
                seed = c_seed
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "seed", "type": "text", "data": seed})
                cfg = c_cfg
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "cfg", "type": "text", "data": cfg})
                sampler_name = c_sampler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "sampler_name", "type": "text", "data": sampler_name})
                scheduler = c_scheduler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "scheduler", "type": "text", "data": scheduler})
        elif set_seed_cfg_sampler =="from node to ctx":
            context = new_context_ed(context, seed=seed, cfg=cfg, sampler=sampler_name, scheduler=scheduler)                
        
        if optional_latent is not None:
            image_width, image_height  = ED_Util.get_latent_size(optional_latent)
            print(f"KSampler TEXT ED: size get from latent (width {image_width} x height {image_height})")
        elif optional_image is not None:
            image_width, image_height  = ED_Util.get_image_size(optional_image)
            print(f"KSampler TEXT ED: size get from image (width {image_width} x height {image_height})")
        else:
            raise Exception("KSamplerTEXT ED: reference image or latent is required.\n\n\n\n\n\n")

        nodes.EmptyLatentImage().generate(image_width, image_height, batch_size=1)[0]
        
        positive_encoded = nodes.CLIPTextEncode().encode(clip, positive)[0]
        negative_encoded = nodes.CLIPTextEncode().encode(clip, negative)[0]
        
        return_dict = _ed_core_sample(
                model, seed, steps, cfg, sampler_name, scheduler,
                positive_encoded, negative_encoded, latent_image, denoise=denoise,
                vae=vae, vae_decode=vae_decode
        )

        _, _, _, latent_list, _, output_images = return_dict["result"]
        if output_images is not None:
            result_ui = nodes.PreviewImage().save_images(
                output_images, prompt=prompt, extra_pnginfo=extra_pnginfo
            )["ui"]
                        
        context = new_context_ed(context, latent=latent_list, images=output_images)                                
        return (context, output_images)

##############################################################################################################
# EXTENSIONS
##############################################################################################################
# Face Detailer ED
class FaceDetailer_ED():
    @classmethod
    def INPUT_TYPES(s):
        if 'UltralyticsDetectorProvider' in NODES:
            bboxs = ["bbox/"+x for x in folder_paths.get_filename_list("ultralytics_bbox")] + ["segm/"+x for x in folder_paths.get_filename_list("ultralytics_segm")]
            segms = ["None"] + ["segm/"+x for x in folder_paths.get_filename_list("ultralytics_segm")]
            sams = ["None"] + [x for x in folder_paths.get_filename_list("sams") if 'hq' not in x]      
        else:
            bboxs = ['bbox/face_yolov8m.pt']
            segms = ['None']
            sams = ['None', 'sam_vit_b_01ec64.pth']
        return {"required": {
                    "context": ("RGTHREE_CONTEXT",),
                    "set_seed_cfg_sampler": (list(KSampler_ED.SET_SEED_CFG_SAMPLER.keys()), {"default": "from context"}),
                    "bbox_detector": (bboxs, ),
                    "segm_detector_opt": (segms, ),
                    "sam_model_opt": (sams, ), 
                    "sam_mode": (["AUTO", "Prefer GPU", "CPU"],),
             
                    "guide_size": ("FLOAT", {"default": 512, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                    "guide_size_for": ("BOOLEAN", {"default": True, "label_on": "bbox", "label_off": "crop_region"}),
                    "max_size": ("FLOAT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                    "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                    "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                    "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                    "scheduler": (SCHEDULERS,),
                    "denoise": ("FLOAT", {"default": 0.5, "min": 0.0001, "max": 1.0, "step": 0.01}),
                    "feather": ("INT", {"default": 5, "min": 0, "max": 100, "step": 1}),
                    "noise_mask": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled"}),
                    "force_inpaint": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled"}),

                    "bbox_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.01}),
                    "bbox_dilation": ("INT", {"default": 10, "min": -512, "max": 512, "step": 1}),
                    "bbox_crop_factor": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10, "step": 0.1}),

                    "sam_detection_hint": (["center-1", "horizontal-2", "vertical-2", "rect-4", "diamond-4", "mask-area", "mask-points", "mask-point-bbox", "none"],),
                    "sam_dilation": ("INT", {"default": 0, "min": -512, "max": 512, "step": 1}),
                    "sam_threshold": ("FLOAT", {"default": 0.93, "min": 0.0, "max": 1.0, "step": 0.01}),
                    "sam_bbox_expansion": ("INT", {"default": 0, "min": 0, "max": 1000, "step": 1}),
                    "sam_mask_hint_threshold": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 1.0, "step": 0.01}),
                    "sam_mask_hint_use_negative": (["False", "Small", "Outter"],),
                    "drop_size": ("INT", {"min": 1, "max": nodes.MAX_RESOLUTION, "step": 1, "default": 10}),                     
                    #"cycle": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
                    },
                "optional": {
                    "image_opt": ("IMAGE",),
                    "wildcard": ("STRING", {"forceInput": True}),
                    "detailer_hook": ("DETAILER_HOOK",),
                    #"wildcard": ("STRING", {"multiline": True, "dynamicPrompts": False}),
                    #"inpaint_model": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                    #"noise_mask_feather": ("INT", {"default": 20, "min": 0, "max": 100, "step": 1}),
                    "scheduler_func_opt": ("SCHEDULER_FUNC",),
                },     
                "hidden": {
                    "my_unique_id": "UNIQUE_ID",
                    "extra_pnginfo": "EXTRA_PNGINFO",}
            }

    RETURN_TYPES = ("RGTHREE_CONTEXT", "IMAGE", "IMAGE", "IMAGE", "MASK", "IMAGE",)
    RETURN_NAMES = ("CONTEXT", "OUTPUT_IMAGE", "CROPPED_REFINED", "CROPPED_ALPHA", "MASK", "CNET_IMAGES",)
    OUTPUT_IS_LIST = (False, False, True, True, False, True,)    
    FUNCTION = "doit_ed"
    CATEGORY = "Efficiency Nodes/Image"
    DESCRIPTION = "This node enhances details by automatically detecting specific objects in the input image using detection models (bbox, segm, sam) and regenerating the image by enlarging the detected area based on the guide size.\nAlthough this node is specialized to simplify the commonly used facial detail enhancement workflow, it can also be used for various automatic inpainting purposes depending on the detection model."

    def doit_ed(self, context, set_seed_cfg_sampler, bbox_detector, segm_detector_opt, sam_model_opt, sam_mode, 
            guide_size, guide_size_for, 
            max_size, seed, steps, cfg, sampler_name, scheduler, denoise, feather, noise_mask, force_inpaint,
            bbox_threshold, bbox_dilation, bbox_crop_factor,
            sam_detection_hint, sam_dilation, sam_threshold, sam_bbox_expansion, sam_mask_hint_threshold,
            sam_mask_hint_use_negative, drop_size, wildcard="", image_opt=None, 
            detailer_hook=None, 
            scheduler_func_opt=None, my_unique_id=None, extra_pnginfo=None):

        _, model, clip, vae, positive, negative, image, c_seed, c_steps, c_cfg, c_sampler, c_scheduler = context_2_tuple_ed(context,["model", "clip", "vae", "positive", "negative",  "images", "seed", "steps", "cfg", "sampler", "scheduler"])

        # GET PROPERTIES #  
        properties = self.get_properties(extra_pnginfo, my_unique_id)
        cycle = int(properties['cycle']) # 1                    
        inpaint_model = properties['inpaint_model'] # False
        noise_mask_feather = int(properties['noise_mask_feather']) # 20

        if image_opt is not None:       
            image = image_opt
            print(f"FaceDetailer ED: Using image_opt instead of context image.")

        if set_seed_cfg_sampler == "from context":
            if c_seed is None:
                raise Exception("FaceDetailer ED: no seed, cfg, sampler, scheduler in the context.\n\n\n\n\n\n")
            else:
                seed = c_seed
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "seed", "type": "text", "data": seed})
                if c_steps is not None:
                    steps = c_steps
                    PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "steps", "type": "text", "data": steps})
                cfg = c_cfg
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "cfg", "type": "text", "data": cfg})
                sampler_name = c_sampler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "sampler_name", "type": "text", "data": sampler_name})
                scheduler = c_scheduler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "scheduler", "type": "text", "data": scheduler})
        elif set_seed_cfg_sampler =="from node to ctx":
            context = new_context_ed(context, seed=seed, cfg=cfg, sampler=sampler_name, scheduler=scheduler)      

        bbox_detector = ED_Util.ultra_detector_model(bbox_detector, "bbox")
        segm_detector_opt = ED_Util.ultra_detector_model(segm_detector_opt, "segm")
        sam_model_opt = ED_Util.load_sam_model(sam_model_opt, sam_mode)                
        
        # GITS
        scheduler = "GITS[coeff=1.2]" if scheduler == "GITS" else scheduler
        
        if 'FaceDetailer' not in NODES:
            ED_Util.try_install_custom_node('ComfyUI Impact Pack', 'https://github.com/ltdrdata/ComfyUI-Impact-Pack')

        result_img, result_cropped_enhanced, result_cropped_enhanced_alpha, result_mask, _, result_cnet_images = \
            NODES['FaceDetailer']().doit(image, model, clip, vae, guide_size, guide_size_for, max_size, 
            seed, steps, cfg, sampler_name, scheduler, positive, negative, denoise, feather, noise_mask, force_inpaint,
            bbox_threshold, bbox_dilation, bbox_crop_factor, sam_detection_hint, sam_dilation, 
            sam_threshold, sam_bbox_expansion, sam_mask_hint_threshold,
            sam_mask_hint_use_negative, drop_size, bbox_detector, wildcard, cycle=cycle,
            sam_model_opt=sam_model_opt, segm_detector_opt=segm_detector_opt, detailer_hook=detailer_hook, 
            inpaint_model=inpaint_model, noise_mask_feather=noise_mask_feather,
            scheduler_func_opt=scheduler_func_opt, tiled_encode=properties['tiled_vae_decode'], tiled_decode=properties['tiled_vae_decode'])

        context = new_context_ed(context, images=result_img) #RE 
        return (context, result_img, result_cropped_enhanced, result_cropped_enhanced_alpha, result_mask, result_cnet_images,)

    @staticmethod
    def get_properties(extra_pnginfo, my_unique_id):
        properties = {
            "tiled_vae_decode": False,
            "cycle" :1,
            "inpaint_model" : False,
            "noise_mask_feather" : 20
        }
        
        if extra_pnginfo and "workflow" in extra_pnginfo:
            workflow = extra_pnginfo["workflow"]
            for node in workflow["nodes"]:
                if node["id"] == int(my_unique_id):
                    properties['tiled_vae_decode'] = node["properties"]["Use tiled VAE decode"]
                    properties['cycle'] = node["properties"]["cycle"]
                    properties['inpaint_model'] = node["properties"]["inpaint model"]
                    properties['noise_mask_feather'] = node["properties"]["noise mask feather"]

        return properties


##############################################################################################################
# Mask Detailer ED
class MaskDetailer_ED():
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "context": ("RGTHREE_CONTEXT",),
                    "set_seed_cfg_sampler": (list(KSampler_ED.SET_SEED_CFG_SAMPLER.keys()), {"default": "from context"}),

                    "guide_size": ("FLOAT", {"default": 512, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                    "guide_size_for": ("BOOLEAN", {"default": True, "label_on": "mask bbox", "label_off": "crop region"}),
                    "max_size": ("FLOAT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                    "mask_mode": ("BOOLEAN", {"default": True, "label_on": "masked only", "label_off": "whole"}),

                    "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                    "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                    "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                    "scheduler": (SCHEDULERS,),
                    "denoise": ("FLOAT", {"default": 0.5, "min": 0.0001, "max": 1.0, "step": 0.01}),

                    "feather": ("INT", {"default": 5, "min": 0, "max": 100, "step": 1}),
                    "crop_factor": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10, "step": 0.1}),
                    "drop_size": ("INT", {"min": 1, "max": nodes.MAX_RESOLUTION, "step": 1, "default": 10}),
                    "refiner_ratio": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0}),
                    "batch_size": ("INT", {"default": 1, "min": 1, "max": 100}),

                    "cycle": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
                },
                "optional": {
                    "detailer_hook": ("DETAILER_HOOK",),
                    "inpaint_model": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                    "noise_mask_feather": ("INT", {"default": 20, "min": 0, "max": 100, "step": 1}),
                    "bbox_fill": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                    "contour_fill": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled"}),
                    "scheduler_func_opt": ("SCHEDULER_FUNC",),
                },
                "hidden": {"my_unique_id": "UNIQUE_ID",},
            }

    RETURN_TYPES = ("RGTHREE_CONTEXT", "IMAGE", "IMAGE", "IMAGE", )
    RETURN_NAMES = ("CONTEXT", "OUTPUT_IMAGE", "CROPPED_REFINED", "CROPPED_ALPHA", )
    OUTPUT_IS_LIST = (False, False, True, True,)
    FUNCTION = "doit_ed"

    CATEGORY = "Efficiency Nodes/Image"

    @staticmethod
    def mask_sampling(image, mask, model, clip, vae, positive, negative, guide_size, guide_size_for, max_size, mask_mode,
            seed, steps, cfg, sampler_name, scheduler, denoise,
            feather, crop_factor, drop_size, refiner_ratio, batch_size, cycle, 
            detailer_hook, inpaint_model, noise_mask_feather,
            bbox_fill=False, contour_fill=True, scheduler_func_opt=None):
        
        # GITS
        scheduler = "GITS[coeff=1.2]" if scheduler == "GITS" else scheduler
        
        basic_pipe = (model, clip, vae, positive, negative)
        
        if 'MaskDetailerPipe' not in NODES:
            ED_Util.try_install_custom_node('ComfyUI Impact Pack', 'https://github.com/ltdrdata/ComfyUI-Impact-Pack')

        enhanced_img_batch, cropped_enhanced_list, cropped_enhanced_alpha_list, _, _ = \
            NODES['MaskDetailerPipe']().doit(image, mask, basic_pipe, 
            guide_size, guide_size_for, max_size, mask_mode, seed, steps, cfg, sampler_name, 
            scheduler, denoise, feather, crop_factor, drop_size, refiner_ratio, 
            batch_size, cycle, None, detailer_hook, inpaint_model, noise_mask_feather,
            bbox_fill, contour_fill, scheduler_func_opt)
        return (enhanced_img_batch, cropped_enhanced_list, cropped_enhanced_alpha_list)                
        
    def doit_ed(self, context, set_seed_cfg_sampler, guide_size, guide_size_for, max_size, mask_mode,
            seed, steps, cfg, sampler_name, scheduler, denoise,
            feather, crop_factor, drop_size, refiner_ratio, batch_size, cycle=1,
            detailer_hook=None, inpaint_model=False, noise_mask_feather=0,
            bbox_fill=False, contour_fill=True, scheduler_func_opt=None, my_unique_id=None):

        _, model, clip, vae, positive, negative, image, c_batch, c_seed, c_steps, c_cfg, c_sampler, c_scheduler, mask = context_2_tuple_ed(context,["model", "clip", "vae", "positive", "negative",  "images", "step_refiner", "seed", "steps", "cfg", "sampler", "scheduler", "mask"])

        # if image_opt is not None:
            # image = image_opt
            # print(f"MaskDetailer ED: Using image_opt instead of context image.")
        # if mask_opt is not None:
            # mask = mask_opt
            # print(f"MaskDetailer ED: Using mask_opt instead of context mask.")

        if set_seed_cfg_sampler == "from context":
            if c_seed is None:
                raise Exception("MaskDetailer ED: no seed, cfg, sampler, scheduler in the context.\n\n\n\n\n\n")
            else:
                seed = c_seed
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "seed", "type": "text", "data": seed})
                if c_steps is not None:
                    steps = c_steps
                    PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "steps", "type": "text", "data": steps})
                cfg = c_cfg
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "cfg", "type": "text", "data": cfg})
                sampler_name = c_sampler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "sampler_name", "type": "text", "data": sampler_name})
                scheduler = c_scheduler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "scheduler", "type": "text", "data": scheduler})
                # batch_size = c_batch
                # PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "batch_size", "type": "text", "data": batch_size})
        elif set_seed_cfg_sampler =="from node to ctx":
            context = new_context_ed(context, seed=seed, cfg=cfg, sampler=sampler_name, scheduler=scheduler)      
        
        enhanced_img_batch, cropped_enhanced_list, cropped_enhanced_alpha_list = \
            MaskDetailer_ED.mask_sampling(image, mask, model, clip, vae, positive, negative,
            guide_size, guide_size_for, max_size, mask_mode,
            seed, steps, cfg, sampler_name, scheduler, denoise,
            feather, crop_factor, drop_size, refiner_ratio, batch_size, cycle,
            detailer_hook, inpaint_model, noise_mask_feather,
            bbox_fill, contour_fill, scheduler_func_opt)

        context = new_context_ed(context, images=enhanced_img_batch) #RE 
        return (context, enhanced_img_batch, cropped_enhanced_list, cropped_enhanced_alpha_list,)

##############################################################################################################
# Detailer (SEGS) ED
class DetailerForEach_ED():
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
                    "context": ("RGTHREE_CONTEXT",),
                    "segs": ("SEGS", ),
                    "set_seed_cfg_sampler": (list(KSampler_ED.SET_SEED_CFG_SAMPLER.keys()), {"default": "from context"}),

                    "guide_size": ("FLOAT", {"default": 512, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                    "guide_size_for": ("BOOLEAN", {"default": True, "label_on": "mask bbox", "label_off": "crop region"}),
                    "max_size": ("FLOAT", {"default": 1024, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                    "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                    "steps": ("INT", {"default": 20, "min": 1, "max": 10000}),
                    "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                    "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                    "scheduler": (SCHEDULERS,),
                    "denoise": ("FLOAT", {"default": 0.5, "min": 0.0001, "max": 1.0, "step": 0.01}),
                    "feather": ("INT", {"default": 5, "min": 0, "max": 100, "step": 1}),
                    
                    "noise_mask": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled"}),
                    "force_inpaint": ("BOOLEAN", {"default": True, "label_on": "enabled", "label_off": "disabled"}),
                    "wildcard": ("STRING", {"multiline": True, "dynamicPrompts": False}),

                    "cycle": ("INT", {"default": 1, "min": 1, "max": 10, "step": 1}),
                },
                "optional": {
                    "image_opt": ("IMAGE",),
                    "detailer_hook": ("DETAILER_HOOK",),
                    "inpaint_model": ("BOOLEAN", {"default": False, "label_on": "enabled", "label_off": "disabled"}),
                    "noise_mask_feather": ("INT", {"default": 20, "min": 0, "max": 100, "step": 1}),
                    "scheduler_func_opt": ("SCHEDULER_FUNC",),
                },
                "hidden": {
                    "my_unique_id": "UNIQUE_ID",
                    "extra_pnginfo": "EXTRA_PNGINFO",}
            }

    RETURN_TYPES = ("RGTHREE_CONTEXT", "SEGS", "IMAGE", "IMAGE", "IMAGE", "IMAGE", )
    RETURN_NAMES = ("CONTEXT", "SEGS", "OUTPUT_IMAGE", "CROPPED_REFINED", "CROPPED_REFINED_ALPHA", "CNET_IMAGES",)
    OUTPUT_IS_LIST = (False, False, False, True, True, True)
    
    FUNCTION = "doit_ed"

    CATEGORY = "Efficiency Nodes/Image"
    DESCRIPTION = "It enhances details by inpainting each region within the detected area bundle (SEGS) after enlarging them based on the guide size."    
        
    def doit_ed(self, context, set_seed_cfg_sampler, segs, guide_size, guide_size_for, max_size, 
            seed, steps, cfg, sampler_name, scheduler,
            denoise, feather, noise_mask, force_inpaint, wildcard, cycle=1,
            image_opt=None, detailer_hook=None, refiner_basic_pipe_opt=None,
            inpaint_model=False, noise_mask_feather=0, 
            scheduler_func_opt=None, my_unique_id=None, extra_pnginfo=None):
        
        _, model, clip, vae, positive, negative, image, c_batch, c_seed, c_steps, c_cfg, c_sampler, c_scheduler, mask = context_2_tuple_ed(context,["model", "clip", "vae", "positive", "negative",  "images", "step_refiner", "seed", "steps", "cfg", "sampler", "scheduler", "mask"])

        # GET PROPERTIES #  
        properties = self.get_properties(extra_pnginfo, my_unique_id)

        if image_opt is not None:
            image = image_opt
            print(f"Detailer (SEGS) ED: Using image_opt instead of context image.")
        
        if len(image) > 1:
            raise Exception('[Impact Pack] ERROR: Detailer (SEGS) ED does not allow image batches.\nPlease refer to https://github.com/ltdrdata/ComfyUI-extension-tutorials/blob/Main/ComfyUI-Impact-Pack/tutorial/batching-detailer.md for more information.')

        if set_seed_cfg_sampler == "from context":
            if c_seed is None:
                raise Exception("Detailer (SEGS) ED: no seed, cfg, sampler, scheduler in the context.\n\n\n\n\n\n")
            else:
                seed = c_seed
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "seed", "type": "text", "data": seed})
                if c_steps is not None:
                    steps = c_steps
                    PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "steps", "type": "text", "data": steps})
                cfg = c_cfg
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "cfg", "type": "text", "data": cfg})
                sampler_name = c_sampler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "sampler_name", "type": "text", "data": sampler_name})
                scheduler = c_scheduler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "scheduler", "type": "text", "data": scheduler})
        elif set_seed_cfg_sampler =="from node to ctx":
            context = new_context_ed(context, seed=seed, cfg=cfg, sampler=sampler_name, scheduler=scheduler)

        # GITS
        scheduler = "GITS[coeff=1.2]" if scheduler == "GITS" else scheduler

        if 'DetailerForEachDebug' not in NODES:
            ED_Util.try_install_custom_node('ComfyUI Impact Pack', 'https://github.com/ltdrdata/ComfyUI-Impact-Pack')

        enhanced_img, _, cropped_enhanced, cropped_enhanced_alpha, cnet_pil_list = \
            NODES['DetailerForEachDebug']().doit(image, segs, model, clip, vae, guide_size, 
            guide_size_for, max_size, seed, steps, cfg, sampler_name, scheduler, positive, negative, denoise,
            feather, noise_mask, force_inpaint, wildcard, detailer_hook=detailer_hook,
            cycle=cycle, inpaint_model=inpaint_model, noise_mask_feather=noise_mask_feather,
            scheduler_func_opt=scheduler_func_opt, tiled_encode=properties['tiled_vae_decode'], tiled_decode=properties['tiled_vae_decode'])

        context = new_context_ed(context, images=enhanced_img) #RE 
        return (context, segs, enhanced_img, cropped_enhanced, cropped_enhanced_alpha, cnet_pil_list,)
        
    @staticmethod
    def get_properties(extra_pnginfo, my_unique_id):
        properties = {
            "tiled_vae_decode": False,
        }
        
        if extra_pnginfo and "workflow" in extra_pnginfo:
            workflow = extra_pnginfo["workflow"]
            for node in workflow["nodes"]:
                if node["id"] == int(my_unique_id):
                    properties['tiled_vae_decode'] = node["properties"]["Use tiled VAE decode"]

        return properties
        

##############################################################################################################
# Ultimate SD Upscale ED
class UltimateSDUpscaleED():
    SET_TILE_SIZE_FROM = {
        "Image size": 1,
        "Canvas size": 2,
        "Node setting": 3,
    }
    # The modes available for Ultimate SD Upscale
    MODES = {
        "Linear": 1,
        "Chess": 2,
        "None": 3,
    }
    # The seam fix modes
    SEAM_FIX_MODES = {
        "None": 1,
        "Band Pass": 2,
        "Half Tile": 3,
        "Half Tile + Intersections": 4,
    }
    @classmethod
    def INPUT_TYPES(s):
        return {"required": 
                {
                "context": ("RGTHREE_CONTEXT",),
                "set_seed_cfg_sampler": (list(KSampler_ED.SET_SEED_CFG_SAMPLER.keys()), {"default": "from context"}),
                "upscale_model": (folder_paths.get_filename_list("upscale_models"), ),
                "upscale_by": ("FLOAT", {"default": 2, "min": 0.05, "max": 4, "step": 0.05}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000, "step": 1}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                "sampler_name": (comfy.samplers.KSampler.SAMPLERS,),
                "scheduler": (SCHEDULERS,),                        
                "denoise": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01}),
                # Upscale Params
                "mode_type": (list(s.MODES.keys()),),
                #"mode_type": UltimateSDUpscale().INPUT_TYPES()["required"]["mode_type"],
                "set_tile_size_from": (list(s.SET_TILE_SIZE_FROM.keys()), {"default": "Image size"}),
                "tile_width": ("INT", {"default": 512, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                "tile_height": ("INT", {"default": 512, "min": 64, "max": nodes.MAX_RESOLUTION, "step": 8}),
                "mask_blur": ("INT", {"default": 8, "min": 0, "max": 64, "step": 1}),
                "tile_padding": ("INT", {"default": 32, "min": 0, "max": nodes.MAX_RESOLUTION, "step": 8}),
                # Seam fix params
                "seam_fix_mode": (list(s.SEAM_FIX_MODES.keys()),),
                #"seam_fix_mode": UltimateSDUpscale().INPUT_TYPES()["required"]["seam_fix_mode"],
                "seam_fix_denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "seam_fix_width": ("INT", {"default": 64, "min": 0, "max": nodes.MAX_RESOLUTION, "step": 8}),
                "seam_fix_mask_blur": ("INT", {"default": 8, "min": 0, "max": 64, "step": 1}),
                "seam_fix_padding": ("INT", {"default": 16, "min": 0, "max": nodes.MAX_RESOLUTION, "step": 8}),
                # Misc
                "force_uniform_tiles": ("BOOLEAN", {"default": True}),
                "tiled_decode": ("BOOLEAN", {"default": False}),
            },
            "optional": {"image_opt": ("IMAGE",),},
            "hidden": {"my_unique_id": "UNIQUE_ID",},}

    RETURN_TYPES = ("RGTHREE_CONTEXT", "IMAGE", "IMAGE")
    RETURN_NAMES = ("CONTEXT", "OUTPUT_IMAGE", "SOURCE_IMAGE")
    FUNCTION = "upscale_ed"
    CATEGORY = "Efficiency Nodes/Image"

    def upscale_ed(self, context, set_seed_cfg_sampler, upscale_model, upscale_by, 
                seed, steps, cfg, sampler_name, scheduler, denoise, 
                mode_type, set_tile_size_from, tile_width, tile_height, mask_blur, tile_padding,
                seam_fix_mode, seam_fix_denoise, seam_fix_mask_blur,
                seam_fix_width, seam_fix_padding, force_uniform_tiles, tiled_decode, image_opt=None, my_unique_id=None):

        _, model, clip, vae, positive, negative, image, c_seed, c_steps, c_cfg, c_sampler, c_scheduler = context_2_tuple_ed(context,["model", "clip", "vae", "positive", "negative",  "images", "seed", "steps", "cfg", "sampler", "scheduler"])
        
        if image_opt is not None:
            image = image_opt
            print(f"UltimateSDUpscale ED: Using image_opt instead of context image.")
        if set_seed_cfg_sampler == "from context":
            if c_seed is None:
                raise Exception("UltimateSDUpscale ED: no seed, cfg, sampler, scheduler in the context.\n\n\n\n\n\n")
            else:
                seed = c_seed
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "seed", "type": "text", "data": seed})
                if c_steps is not None:
                    steps = c_steps
                    PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "steps", "type": "text", "data": steps})
                cfg = c_cfg
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "cfg", "type": "text", "data": cfg})
                sampler_name = c_sampler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "sampler_name", "type": "text", "data": sampler_name})
                scheduler = c_scheduler
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "scheduler", "type": "text", "data": scheduler})
        elif set_seed_cfg_sampler =="from node to ctx":
            context = new_context_ed(context, seed=seed, cfg=cfg, sampler=sampler_name, scheduler=scheduler)
    
        if set_tile_size_from == "Image size":
            tile_width, tile_height = ED_Util.get_image_size(image)
            PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "tile_width", "type": "text", "data": tile_width})
            PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "tile_height", "type": "text", "data": tile_height})
        elif set_tile_size_from == "Canvas size":
            tile_width, tile_height = ED_Util.get_image_size(image)
            tile_height = tile_height * upscale_by
            tile_width = tile_width * upscale_by
            PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "tile_width", "type": "text", "data": tile_width})
            PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "tile_height", "type": "text", "data": tile_height})
        
        upscaler = ED_Util.load_upscale_model(upscale_model)

        if 'UltimateSDUpscale' not in NODES:
            ED_Util.try_install_custom_node('UltimateSDUpscale', 'https://github.com/ssitu/ComfyUI_UltimateSDUpscale')

        tensor = NODES['UltimateSDUpscale']().upscale(image, model, 
                positive, negative, vae, upscale_by, seed,
                steps, cfg, sampler_name, scheduler, denoise, upscaler,
                mode_type, tile_width, tile_height, mask_blur, tile_padding,
                seam_fix_mode, seam_fix_denoise, seam_fix_mask_blur,
                seam_fix_width, seam_fix_padding, force_uniform_tiles, tiled_decode)[0]
        
        context = new_context_ed(context, images=tensor) #RE        
        return (context, tensor, image,)

#######################################################################################################
# SUPIR UPSCALER ED
#######################################################################################################
# SUPIR model loader ED
class SUPIR_Model_Loader_ED:
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "context": ("RGTHREE_CONTEXT",),
            "upscale_model": (["🚫 Do not upscale"] + folder_paths.get_filename_list("upscale_models"), ),
            "upscale_by": ("FLOAT", {"default": 2, "min": 0.05, "max": 4, "step": 0.05}),
            "rescale_method": (["nearest-exact", "bilinear", "area", "bicubic", "lanczos"],),
            "supir_model": (folder_paths.get_filename_list("checkpoints"),),
            "fp8_unet": ("BOOLEAN", {"default": False}),
            "diffusion_dtype": (['fp16', 'bf16', 'fp32', 'auto'], {"default": 'auto'}),
            },
            "optional": {
                "high_vram": ("BOOLEAN", {"default": False}),
            }
        }

    RETURN_TYPES = ("RGTHREE_CONTEXT", "SUPIRMODEL", "SUPIRVAE", "IMAGE")
    RETURN_NAMES = ("CONTEXT", "SUPIR_MODEL","SUPIR_VAE", "UPSCALED_IMAGE")
    FUNCTION = "process_ed"
    CATEGORY = "Efficiency Nodes/Loaders"
    DESCRIPTION = """
Loads the SUPIR model and merges it with the SDXL model.  

Diffusion type should be kept on auto, unless you have issues loading the model.  
fp8_unet casts the unet weights to torch.float8_e4m3fn, which saves a lot of VRAM but has slight quality impact.  
high_vram: uses Accelerate to load weights to GPU, slightly faster model loading.
"""

    def upscale(self, upscale_model, image, upscale_by, rescale_method):
        samples = image.movedim(-1,1)
        width = round(samples.shape[3])
        height = round(samples.shape[2])
        target_width = round(samples.shape[3] * upscale_by)
        target_height = round(samples.shape[2] * upscale_by)
        samples = ImageUpscaleWithModel().upscale(upscale_model, image)[0].movedim(-1,1)

        upscaled_width = round(samples.shape[3])
        upscaled_height = round(samples.shape[2])

        if upscaled_width != target_width or upscaled_height != target_height:
            samples = comfy.utils.common_upscale(samples, target_width, target_height, rescale_method, "disabled")
    
        samples = samples.movedim(1,-1)
        return (samples)

    def process_ed(self, context, upscale_model, upscale_by, rescale_method, supir_model, diffusion_dtype, fp8_unet, high_vram=False):
        
        _, model, clip, vae, image = context_2_tuple_ed(context,["model", "clip", "vae", "images"])
        
        if upscale_model != "🚫 Do not upscale":
            upscaler = ED_Util.load_upscale_model(upscale_model)
            upscaled_image = self.upscale(upscaler, image, upscale_by, rescale_method)
        else:
            upscaled_image = image

        if 'SUPIR_model_loader_v2' not in NODES:
            ED_Util.try_install_custom_node('ComfyUI-SUPIR', 'https://github.com/kijai/ComfyUI-SUPIR')

        sup_model, sup_vae = NODES['SUPIR_model_loader_v2']().process(supir_model, diffusion_dtype,
            fp8_unet, model, clip, vae, high_vram=False)
        return (context, sup_model, sup_vae, upscaled_image)

#####################################################################################################
# SUPIR Sampler ED
class SUPIR_Sampler_ED():
    @classmethod
    def INPUT_TYPES(s):
        return {"required": 
                {
                "context": ("RGTHREE_CONTEXT",),
                "SUPIR_model": ("SUPIRMODEL",),
                "SUPIR_vae": ("SUPIRVAE",),                        
                "set_seed_cfg_sampler": (list(KSampler_ED.SET_SEED_CFG_SAMPLER.keys()), {"default": "from context"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 10000, "step": 1}),
                "cfg": ("FLOAT", {"default": 8.0, "min": 0.0, "max": 100.0}),
                "EDM_s_churn": ("INT", {"default": 5, "min": 0, "max": 40, "step": 1}),
                "s_noise": ("FLOAT", {"default": 1.003, "min": 1.0, "max": 1.1, "step": 0.001}),
                "DPMPP_eta": ("FLOAT", {"default": 1.0, "min": 0, "max": 10.0, "step": 0.01}),
                "control_scale_start": ("FLOAT", {"default": 1.0, "min": 0, "max": 10.0, "step": 0.01}),
                "control_scale_end": ("FLOAT", {"default": 1.0, "min": 0, "max": 10.0, "step": 0.01}),
                "restore_cfg": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 20.0, "step": 0.01}),
                "keep_model_loaded": ("BOOLEAN", {"default": False}),
                "sampler": (['RestoreDPMPP2MSampler', 'RestoreEDMSampler', 'TiledRestoreDPMPP2MSampler',
                                 'TiledRestoreEDMSampler',], {"default": 'RestoreEDMSampler' }),
                "use_tiled_vae": ("BOOLEAN", {"default": True}),
                "vae_tile_size": ("INT", {"default": 512, "min": 64, "max": 8192, "step": 64}),
                #"decoder_tile_size": ("INT", {"default": 512, "min": 64, "max": 8192, "step": 64}),
                "encoder_dtype": (['bf16', 'fp32', 'auto' ], {"default": 'auto'}),
            },
            "optional": {
                "image_opt": ("IMAGE",),
                "sampler_tile_size": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 32}),
                "sampler_tile_stride": ("INT", {"default": 512, "min": 32, "max": 2048, "step": 32}),
            },
            "hidden": {"my_unique_id": "UNIQUE_ID",},}

    RETURN_TYPES = ("RGTHREE_CONTEXT", "IMAGE", "IMAGE")
    RETURN_NAMES = ("CONTEXT", "OUTPUT_IMAGE", "SOURCE_IMAGE")
    FUNCTION = "process_ed"
    CATEGORY = "Efficiency Nodes/Image"
    DESCRIPTION = """
- **latent:**
Latent to sample from, when using SUPIR latent this is just for the noise shape,  
it's actually not used otherwise here. Identical to feeding this comfy empty latent.  
If fed anything else it's used as it is, no noise is added.  
- **cfg:**
Linearly scaled CFG is always used, first step will use the cfg_scale_start value,  
and that is interpolated to the cfg_scale_end value at last step.  
To disable scaling set these values to be the same.  
- **EDM_s_churn:**
controls the rate of adaptation of the diffusion process to changes in noise levels  
over time. Has no effect with DPMPP samplers.  
- **s_noise:**
This parameter directly controls the amount of noise added to the image at each  
step of the diffusion process.  
- **DPMPP_eta:**
Scaling factor that influences the diffusion process by adjusting how the denoising  
process adapts to changes in noise levels over time.
No effect with EDM samplers.  
- **control_scale:**
The strenght of the SUPIR control model, scales linearly from start to end.  
Lower values allow more freedom from the input image.  
- **restore_cfg:**
Controls the degree of restoration towards the original image during the diffusion   
process. It allows for dome fine-tuning of the process.  
- **samplers:**
EDM samplers need lots of steps but generally have better quality.  
DPMPP samplers work well with lower steps, good for lightning models.  
Tiled samplers enable tiled diffusion process, this is very slow but allows higher  
resolutions to be used by saving VRAM.  Tile size should be chosen so the image  
is evenly tiled.  Tile stride affects the overlap of the tiles.  Check the  
SUPIR Tiles -node for preview to understand how the image is tiled.

"""

    def process_ed(self, context, SUPIR_model, SUPIR_vae, set_seed_cfg_sampler, seed, steps, cfg, EDM_s_churn, s_noise, DPMPP_eta, control_scale_start, control_scale_end, restore_cfg, keep_model_loaded, sampler,
    use_tiled_vae, vae_tile_size, encoder_dtype, image_opt=None, sampler_tile_size=1024, sampler_tile_stride=512, my_unique_id=None):
    
        _, positive_prompt, negative_prompt, source_image, c_seed, c_steps, c_cfg = context_2_tuple_ed(context,["text_pos_g", "text_neg_g",  "images", "seed", "steps", "cfg"])
        
        if image_opt is None:
            image_opt = source_image
        
        if set_seed_cfg_sampler == "from context":
            if c_seed is None:
                raise Exception("UltimateSDUpscale ED: no seed, cfg, sampler, scheduler in the context.\n\n\n\n\n\n")
            else:
                seed = c_seed
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "seed", "type": "text", "data": seed})
                # if c_steps is not None:
                    # steps = c_steps
                    # PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "steps", "type": "text", "data": steps})
                cfg = c_cfg
                PromptServer.instance.send_sync("ed-node-feedback", {"node_id": my_unique_id, "widget_name": "cfg", "type": "text", "data": cfg})
        elif set_seed_cfg_sampler =="from node to ctx":
            context = new_context_ed(context, seed=seed, cfg=cfg)
    
        if 'SUPIR_first_stage' not in NODES:
            ED_Util.try_install_custom_node('ComfyUI-SUPIR', 'https://github.com/kijai/ComfyUI-SUPIR')

        # SUPIR_first_stage
        SUPIR_vae2, denoised_image, denoised_latent = NODES['SUPIR_first_stage']().process(SUPIR_vae, image_opt, encoder_dtype, use_tiled_vae, vae_tile_size, vae_tile_size)
    
        # SUPIR_conditioner
        positive_encoded, negative_encoded = NODES['SUPIR_conditioner']().condition(SUPIR_model, denoised_latent, positive_prompt, negative_prompt, captions="")
    
        # SUPIR_encode
        SUPIR_latent = NODES['SUPIR_encode']().encode(SUPIR_vae2, denoised_image, encoder_dtype, use_tiled_vae, vae_tile_size)[0]
    
        # SUPIR_sample
        SUPIR_latent = NODES['SUPIR_sample']().sample(SUPIR_model, SUPIR_latent, steps, seed, 
            cfg, EDM_s_churn, s_noise, positive_encoded, negative_encoded, cfg, control_scale_start, control_scale_end, 
            restore_cfg, keep_model_loaded, DPMPP_eta, sampler, sampler_tile_size=1024, sampler_tile_stride=512)[0]
        
        # SUPIR_decode
        output_image = NODES['SUPIR_decode']().decode(SUPIR_vae, SUPIR_latent, use_tiled_vae, vae_tile_size)[0]
        context = new_context_ed(context, images=output_image)
        
        return (context, output_image, source_image)


##############################################################################################################
# NODE MAPPING
##############################################################################################################

# Power Lora Loader 的 ED 原生实现：不继承、不查找 rgthree。
class _FlexibleLoraInputs(dict):
    """允许前端动态提交 lora_1、lora_2 等 Power Loader 参数。"""
    def __getitem__(self, key):
        return dict.__getitem__(self, key) if dict.__contains__(self, key) else ("*",)
    def __contains__(self, key):
        return True

class PowerLoraLoaderStackED:
    RETURN_TYPES = ("RGTHREE_CONTEXT", "ED_LORA_PIPE", "MODEL", "CLIP", "LORA_STACK")
    RETURN_NAMES = ("CONTEXT", "LORA_PIPE", "MODEL", "CLIP", "LORA_STACK")
    CATEGORY = "Efficiency Nodes/Loaders"
    FUNCTION = "load_loras"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {}, "optional": _FlexibleLoraInputs({"model": ("MODEL",), "clip": ("CLIP",)})}

    def load_loras(self, model=None, clip=None, **kwargs):
        base_model, base_clip = model, clip
        stack = []
        available_loras = []
        for key, value in kwargs.items():
            if not key.upper().startswith("LORA_") or not isinstance(value, dict):
                continue
            name = value.get("lora")
            if name and name not in available_loras:
                available_loras.append(name)
            if not value.get("on") or not name:
                continue
            sm = float(value.get("strength", 0.0))
            sc = value.get("strengthTwo", sm)
            sc = sm if sc is None else float(sc)
            stack.append((name, sm, sc))
            if (sm != 0 or sc != 0) and model is not None:
                if os.path.isabs(str(name)):
                    lora, metadata = comfy.utils.load_torch_file(str(name), safe_load=True, return_metadata=True)
                    model, clip = comfy.sd.load_lora_for_models(
                        model, clip, lora, sm, sc, lora_metadata=metadata
                    )
                else:
                    model, clip = nodes.LoraLoader().load_lora(model, clip, name, sm, sc)
        print(f"[ED-CORE] Power Loader stack count={len(stack)}: {stack}")
        for obj, attr, value in ((model, "_xy_base_model", base_model), (clip, "_xy_base_clip", base_clip)):
            try:
                setattr(obj, attr, value)
            except Exception:
                pass
        lora_pipe = EDLoraPipe(
            base_model, base_clip, model, clip, stack,
            available_loras=available_loras,
        )
        context = new_context_ed(None, model=model, clip=clip, lora_pipe=lora_pipe)
        print(
            f"[ED-CORE] Power Loader fingerprint={lora_pipe.fingerprint}; "
            f"available rows={len(lora_pipe.available_loras)}; external plugin dependency: none"
        )
        return (context, lora_pipe, model, clip, stack)


# <1> 创建 ED 原生 LoRA 扫描计划；该节点不加载模型，也不编码提示词。
class EDLoraSweep:
    # Rows are created by the frontend only when requested. Keeping this as a
    # limit (rather than pre-registering inputs) avoids a permanently tall node.
    MAX_SCAN_LORAS = 50
    @classmethod
    def INPUT_TYPES(cls):
        axis_values = [
            "X Model", "X Clip", "Y Model", "Y Clip",
            "X Model and Clip", "Y Model and Clip",
        ]
        inputs = {
            "required": {
                "lora_pipe": ("ED_LORA_PIPE",),
                "apply_normalizer": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "默认 false 走原流程（只覆盖扫描目标强度，其余按 Power Loader 原强度）；"
                               "true 时每个扫描单元格都套用工作流中 LoRA Weight Normalizer ED 的设置："
                               "排除行按 扫描强度 × 行倍率，Normalize 行按 min_strength_map / target_weight / rounding 映射。",
                }),
                "batch_count": ("INT", {"default": 3, "min": 1, "max": 50, "step": 1}),
                "lora_count": ("INT", {"default": 1, "min": 0, "max": cls.MAX_SCAN_LORAS, "step": 1}),
                "axis": (axis_values, {"default": "X Model"}),
            },
            # Dynamic row widgets are optional wildcard inputs. They are not
            # part of INPUT_TYPES until the user creates the corresponding UI
            # row, matching the runtime shape of a Stacker node.
            "optional": _FlexibleLoraInputs({"script": ("SCRIPT",)}),
            "hidden": {
                "prompt": "PROMPT",
                "extra_pnginfo": "EXTRA_PNGINFO",
                "my_unique_id": "UNIQUE_ID",
            },
        }
        return inputs

    # Appending LORA_NAMES preserves the indexes of the three historical
    # execution outputs used by existing XY workflows.
    RETURN_TYPES = ("SCRIPT", "ED_XY_LORA_PLAN", "XY", "STRING")
    RETURN_NAMES = ("SCRIPT", "XY_LORA_PLAN", "XY_AXIS", "LORA_NAMES")
    FUNCTION = "build_plan"
    CATEGORY = "Efficiency Nodes/XY Inputs"

    def build_plan(self, lora_pipe, apply_normalizer=False, batch_count=3,
                   lora_count=0, axis="X Model",
                   script=None, prompt=None, extra_pnginfo=None, my_unique_id=None,
                   **kwargs):
        original_pipe = lora_pipe
        lora_pipe = _resolve_ed_lora_pipe(lora_pipe)
        if not isinstance(lora_pipe, EDLoraPipe):
            raise ValueError(
                "XY LoRA Sweep ED 未收到有效的 ED_LORA_PIPE；"
                "请连接 Power Lora Loader ED 或 Context Big ED 的 LORA_PIPE 输出，"
                f"收到类型={type(original_pipe).__name__}。"
            )
        print(
            f"[XY-ED-STACKER] pipe fingerprint={lora_pipe.fingerprint} "
            f"available_rows={len(lora_pipe.available_loras)}"
        )
        rows = []
        # Stacker-style dynamic rows are the canonical contract. Only the
        # rows created by the frontend up to lora_count are read.
        count, rows = normalize_sweep_rows(lora_count, kwargs, self.MAX_SCAN_LORAS)
        print(f"[XY-ED-STACKER] count={count}, enabled_rows={rows}")

        # Dynamic rows are the only supported source of targets.  Keeping one
        # canonical shape prevents stale single-target fields from reappearing
        # in the frontend and makes lora_count authoritative.
        if not rows:
            for key, value in kwargs.items():
                if not (key.startswith("scan_lora_") and key.endswith("_row") and isinstance(value, dict)):
                    continue
                if value.get("on", True) and value.get("lora") not in (None, "None"):
                    first = float(value.get("first_strength", 1.0))
                    last = float(value.get("last_strength", 1.0))
                    rows.append((
                        value["lora"], first, last,
                        float(value.get("clip_first_strength", first)),
                        float(value.get("clip_last_strength", last)),
                    ))
        # An XY input may intentionally remain in a workflow only to expose
        # its optional STRING output.  Treat no enabled rows as a real
        # pass-through, not as a graph-wide error: the ordinary sampler then
        # keeps producing its baseline single image.
        if not rows:
            print(
                f"[XY-ED-V2] inactive axis={axis}: no enabled LoRA rows; "
                "passing through SCRIPT and emitting a Nothing XY axis"
            )
            return (dict(script or {}), None, ("Nothing", [""]), "")

        # A switched-off Power Loader row is still a valid explicit Sweep
        # target.  Expand it into a *plan-only* zero-strength row so both the
        # direct SCRIPT route and XY Plot route can replace it per cell, while
        # the ordinary Power Loader output stays unchanged.  Truly unknown
        # stale names remain a safe no-op instead of a graph-wide exception.
        available_keys = {
            normalize_name(name) for name in getattr(lora_pipe, "available_loras", [])
        }
        resolved_rows = [row for row in rows if normalize_name(row[0]) in available_keys]
        skipped_rows = [row[0] for row in rows if normalize_name(row[0]) not in available_keys]
        if skipped_rows:
            print(
                f"[XY-ED-V2] inactive targets skipped (not a Power Loader row): "
                f"{skipped_rows}"
            )
        if not resolved_rows:
            print(
                f"[XY-ED-V2] inactive axis={axis}: no scan targets remain; "
                "passing through SCRIPT and emitting a Nothing XY axis"
            )
            return (dict(script or {}), None, ("Nothing", [""]), "")
        plan_pipe, appended_targets = lora_pipe.with_disabled_sweep_targets(
            [row[0] for row in resolved_rows]
        )
        if appended_targets:
            print(
                f"[XY-ED-V2] disabled Power Loader targets added to plan at 0/0: "
                f"{appended_targets}; source_stack={lora_pipe.fingerprint}; "
                f"plan_stack={plan_pipe.fingerprint}"
            )
        rows = resolved_rows
        values = generate_sweep_values(batch_count, 0.0, 1.0)
        axis_name, axis_direction, axis_mode = normalize_sweep_axis(axis)
        bound_config = None
        if apply_normalizer:
            cfg = extract_normalizer_config(prompt)
            if cfg is None:
                print(
                    "[XY-ED-NORM] apply_normalizer=True but no LoRA Weight Normalizer ED "
                    "node found in prompt; falling back to raw sweep"
                )
            else:
                bound_config = bind_normalizer_config(
                    cfg,
                    stack=lora_pipe.stack,
                    available_loras=getattr(lora_pipe, "available_loras", []),
                )
                print(
                    f"[XY-ED-NORM] sweep apply_normalizer=True source=#{cfg['source_node']} "
                    f"mode={bound_config['mode']} min_map={bound_config['min_strength_map']:.2f} "
                    f"target={bound_config['target_weight']:.2f} "
                    f"rounding_norm={bound_config['rounding_normalize']} "
                    f"rounding_excl={bound_config['rounding_exclude']} "
                    f"excluded={bound_config['excluded_names']} "
                    f"multipliers={bound_config['excluded_multipliers']}"
                )
                if bound_config.get("unknown_exclude_rows"):
                    print(
                        "[XY-ED-NORM] unknown exclude rows ignored: "
                        f"{bound_config['unknown_exclude_rows']}"
                    )
        plan = EDLoraSweepPlan(
            plan_pipe,
            [item[0] for item in rows],
            values,
            target_specs=rows,
            axis_mode=axis_mode,
        )
        plan.normalizer_config = bound_config
        result = dict(script or {})
        result["ed_lora_sweep_v2"] = plan
        resolved_values = [axis_value.label for axis_value in plan.axis_values()]
        print(
            f"[XY-ED-V2] plan targets={plan.target_names}, normalized_values={plan.values}, "
            f"axis_mode={axis_mode}, model_ranges={plan.model_ranges}, "
            f"clip_ranges={plan.clip_ranges}, resolved_values={resolved_values}, "
            f"base_stack={plan_pipe.fingerprint}"
        )
        axis_type = "ED_LORA_SWEEP_X" if axis_direction == "X" else "ED_LORA_SWEEP_Y"
        axis = (axis_type, plan.axis_values())
        lora_names = format_lora_names(item[0] for item in rows)
        print(
            f"[XY-ED-V2] axis={axis_type}, target={plan.target_name}, "
            f"normalized_values={values}, resolved_values={resolved_values}, "
            f"lora_names={lora_names}"
        )
        return (result, plan, axis, lora_names)

# <N> LoRA 权重归一化：自动读取 Power Lora Loader ED 的启用堆栈，复刻
# Star Dynamic LoRA Weight 的 normalize / blend 数学；不需要手动复制 LoRA 行，
# 只暴露 mode / target_weight / 排除行（排除行不参与归一化、按原强度单独应用）。
class LoRAWeightNormalizerED:
    MAX_EXCLUDE_LORAS = NORM_MAX_EXCLUDE_LORAS

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_pipe": ("ED_LORA_PIPE",),
                "mode": (["normalize", "blend"], {
                    "default": "normalize",
                    "tooltip": "normalize: 缩放 LoRA 强度使（未排除行）总权重=target_weight；"
                               "blend: 把未排除行按相对权重合并成一个 LoRA 再以 target_weight 应用。",
                }),
                "min_strength_map": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 10.0, "step": 0.01,
                    "tooltip": "LoRA 最低值映射：0=关闭（默认）；>0 时把 Normalize 堆栈里最小的原强度"
                               "映射到该值，其余按 min × (原强度/最小原强度) 等比映射"
                               "（如最小 0.2→0.05，0.4→0.1）。优先级高于 target_weight"
                               "（开启后不再按 target_weight 归一化）；只影响 Normalize 的 LoRA，"
                               "不影响排除行，也不改变 blend 的合并比例。",
                }),
                "target_weight": ("FLOAT", {
                    "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.01,
                    "tooltip": "normalize: 归一化后的总权重（min_strength_map > 0 时不生效）；"
                               "blend: 合并 LoRA 的强度。",
                }),
                "rounding_normalize": (list(NORM_ROUNDING_OPTIONS), {
                    "default": "关闭",
                    "tooltip": "Normalize 的 LoRA 强度四舍五入（未排除行；blend 模式为合并后的总强度）："
                               "关闭 / 保留1位小数点 / 保留2位小数点；开启后应用总权重会在 "
                               "target_weight 附近浮动（如 0.128→0.13，0.256→0.26）。",
                }),
                "rounding_exclude": (list(NORM_ROUNDING_OPTIONS), {
                    "default": "关闭",
                    "tooltip": "排除的 LoRA 最终值四舍五入（Power Loader 原强度 × 该行倍率）："
                               "关闭 / 保留1位小数点 / 保留2位小数点（如 0.800×0.33=0.264 "
                               "→ 保留2位=0.26、保留1位=0.3）。",
                }),
                "exclude_count": ("INT", {
                    "default": 0, "min": 0, "max": cls.MAX_EXCLUDE_LORAS, "step": 1,
                    "tooltip": "排除行数量（不参与归一化，按 Power Loader 原强度 × 每行倍率单独应用）。",
                }),
            },
            # 动态排除行由前端按 exclude_count 创建：exclude_lora_1..N（候选来自
            # 所连 Power Lora Loader 的堆栈）、exclude_lora_N_toggle（行启用开关）、
            # exclude_lora_N_strength（与原模型强度相乘的倍率，默认 1.0）。
            # 没有静态可选插槽。
            "optional": _FlexibleLoraInputs({}),
            # 仅用于把节点编号写入 LORA_PIPE 锁定元数据（下游 Selector INFO 显示来源）。
            "hidden": {"my_unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MODEL", "STRING", "ED_LORA_PIPE")
    RETURN_NAMES = ("MODEL", "INFO", "LORA_PIPE")
    FUNCTION = "apply_normalized"
    CATEGORY = "Efficiency Nodes/Loaders"
    DESCRIPTION = (
        "复刻 Star LoRA Weight Normalizer：从 Power Lora Loader ED 的 LORA_PIPE 自动读取"
        "启用堆栈与强度，按 mode/target_weight 归一化；min_strength_map>0 时改为按"
        "最低值映射（最小原强度映射到该值，优先级高于 target_weight）；排除行按"
        "原强度 × 每行倍率（默认 1.0，如 0.8×0.5=0.4）单独应用。"
        "输出 MODEL、INFO 与携带最终有效强度（normalize：全部行 applied；blend：仅固定排除行）"
        "及锁定排除元数据的 LORA_PIPE，可线性接 LoRA Random Selector ED。"
    )

    @staticmethod
    def _lora_path(name):
        if os.path.isabs(str(name)):
            return str(name)
        return folder_paths.get_full_path_or_raise("loras", name)

    def _load_lora_file(self, name):
        return comfy.utils.load_torch_file(self._lora_path(name), safe_load=True)

    def _apply_one(self, model, name, strength_model):
        if os.path.isabs(str(name)):
            lora = self._load_lora_file(name)
            model_out, _ = comfy.sd.load_lora_for_models(model, None, lora, strength_model, 0.0)
            return model_out
        model_out, _ = nodes.LoraLoader().load_lora(model, None, name, strength_model, 0.0)
        return model_out

    @staticmethod
    def _blend_loras(blend_rows):
        """加权平均合并多个 LoRA（与 Star 的 blend 相同的张量级合并）。"""
        merged = {}
        skipped = []
        for name, weight in blend_rows:
            path = (str(name) if os.path.isabs(str(name))
                    else folder_paths.get_full_path_or_raise("loras", str(name)))
            lora = comfy.utils.load_torch_file(path, safe_load=True)
            for key, tensor in lora.items():
                if not torch.is_tensor(tensor):
                    skipped.append((name, key))
                    continue
                if key in merged:
                    merged[key] = merged[key] + tensor * weight
                else:
                    merged[key] = tensor.float() * weight
        if skipped:
            print(f"[ED-NORM] blend: skipped {len(skipped)} non-tensor entries "
                  f"(first: {skipped[:3]})")
        return merged

    def apply_normalized(self, lora_pipe, mode="normalize", min_strength_map=0.0,
                         target_weight=1.0, rounding_normalize="关闭",
                         rounding_exclude="关闭", exclude_count=0, **kwargs):
        # 兼容旧版单参数 rounding：按旧五档映射到两个新参数（仅当调用方仍传旧键时）。
        legacy_rounding = kwargs.pop("rounding", None)
        if legacy_rounding is not None:
            rounding_normalize, rounding_exclude = legacy_rounding_pair(legacy_rounding)
        my_unique_id = kwargs.pop("my_unique_id", None)
        original_pipe = lora_pipe
        pipe = _resolve_ed_lora_pipe(lora_pipe)
        if not isinstance(pipe, EDLoraPipe):
            raise ValueError(
                "LoRA Weight Normalizer ED 未收到有效的 ED_LORA_PIPE；"
                "请连接 Power Lora Loader ED 的 LORA_PIPE 输出，"
                f"收到类型={type(original_pipe).__name__}。"
            )
        base_model = getattr(pipe, "base_model", None)
        if base_model is None:
            raise ValueError(
                "LoRA Weight Normalizer ED 的 lora_pipe.base_model 为空；"
                "请确认 Power Lora Loader ED 的 MODEL 输入已连接。"
            )

        count, rows = parse_exclude_rows(exclude_count, kwargs, self.MAX_EXCLUDE_LORAS)
        excluded_keys, excluded_names, multipliers, unknown = resolve_exclude_plan(
            rows, getattr(pipe, "available_loras", []), pipe.stack
        )
        if unknown:
            print(f"[ED-NORM] unknown exclude rows ignored: {unknown}")
        plan = build_normalizer_plan(
            pipe.stack, mode, target_weight, excluded_keys,
            rounding_normalize=rounding_normalize,
            rounding_exclude=rounding_exclude,
            excluded_multipliers=multipliers,
            min_strength_map=min_strength_map,
        )
        print(
            f"[ED-CORE] LoRA Weight Normalizer mode={plan['mode']} "
            f"target={plan['target_weight']:.2f} "
            f"min_map={plan['min_strength_map']:.2f}"
            f"{'(active)' if plan['min_strength_map_active'] else ''} "
            f"pipe={pipe.fingerprint} "
            f"stack={len(pipe.stack)} included={len(plan['included_names'])} "
            f"excluded={len(plan['excluded_names'])} factor={plan['factor']:.4f} "
            f"rounding_norm={plan['rounding_normalize']} "
            f"rounding_excl={plan['rounding_exclude']} "
            f"applied_total={plan['applied_total']:.4f} "
            f"excluded_final={plan['excluded_final_total']:.4f} "
            f"exclude_rows={count}"
        )
        report = format_normalizer_report(plan, unknown)
        print(report)

        model_out = base_model
        if plan["mode"] == "normalize":
            for item in plan["items"]:
                strength = float(item["applied"])
                if strength == 0.0:
                    print(f"  [ED-NORM] skip zero-strength row: {item['name']}")
                    continue
                model_out = self._apply_one(model_out, item["name"], strength)
        else:
            for item in plan["items"]:
                if not item["excluded"]:
                    continue
                strength = float(item["applied"])
                if strength == 0.0:
                    print(f"  [ED-NORM] skip zero-strength excluded row: {item['name']}")
                    continue
                model_out = self._apply_one(model_out, item["name"], strength)
            if plan["blend_rows"]:
                merged = self._blend_loras(plan["blend_rows"])
                if merged:
                    model_out, _ = comfy.sd.load_lora_for_models(
                        model_out, None, merged, plan["applied_target_weight"], 0.0
                    )

        # 线性的 LORA_PIPE 输出：normalize 模式为所有行的最终有效强度（included=归一化/
        # 最低值映射后；排除行=原强度×倍率）；blend 模式仅保留固定排除行（included 已合并）。
        # 附带的 ed_locks 让下游 LoRA Random Selector ED 识别排除行（不参与随机/固定保留）。
        new_stack = normalizer_pipe_stack(plan, pipe.stack)
        new_pipe = EDLoraPipe(
            pipe.base_model, pipe.base_clip, model_out, pipe.applied_clip, new_stack,
            available_loras=getattr(pipe, "available_loras", []),
        )
        new_pipe.ed_locks = normalizer_pipe_locks(plan, source_node=my_unique_id)
        if plan["mode"] == "blend":
            print(
                "[ED-NORM] blend mode: LORA_PIPE carries only fixed excluded rows "
                f"({len(new_stack)}); included LoRAs are merged into MODEL"
            )
        print(
            f"[ED-CORE] LoRA Weight Normalizer emitted LORA_PIPE rows={len(new_stack)} "
            f"locked_excluded={len(new_pipe.ed_locks.get('excluded_keys', []))} "
            f"pipe_fingerprint={new_pipe.fingerprint}"
        )
        return (model_out, report, new_pipe)


# <N2> LoRA 随机选择：从 Power Lora Loader ED 的 LORA_PIPE 启用栈中读取候选，
# 可识别 LoRA Weight Normalizer ED 的排除行只保留 Normalize 的 LoRA；随机抽取
# lora_count 个不同 LoRA，并按各槽位 Model{i}S~Model{i}E 采样模型强度（整数/1/2/3位
# 小数四舍五入）。输出已应用随机 LoRA 的 MODEL、携带随机子栈的新 LORA_PIPE 与 INFO。
class LoRARandomSelectorED:
    MAX_RANDOM_LORAS = MAX_RANDOM_LORAS

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "lora_pipe": ("ED_LORA_PIPE",),
                "apply_normalizer": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "与 XY Input: LoRA Sweep 的 apply_normalizer 同语义：默认 false 保持当前行为"
                               "（随机覆盖选中行强度，其余行保留管道基线；若上游是 Normalizer，其归一化已生效）。"
                               "true 时（参数栏高亮黄色）把随机覆盖后的栈重新交给工作流中 LoRA Weight Normalizer ED 映射："
                               "线性接线（Normalizer → Selector）时用 Normalizer 记录在 LORA_PIPE 锁元数据里的"
                               "归一化前原强度重建栈，选中行用随机强度覆盖，再按 min_strength_map / target_weight / "
                               "rounding 映射一次（排除行固定在已应用的锁定强度，不重复乘倍率）；"
                               "也可直接从 Power Loader 接 Selector，由本节点独立完成归一化。",
                }),
                "use_normalizer_excludes": ("BOOLEAN", {
                    "default": DEFAULT_USE_NORMALIZER_EXCLUDES,
                    "tooltip": "是否识别 LoRA Weight Normalizer ED 的启用排除行："
                               "开启时仅从 Normalize 的 LoRA（排除行不参与随机）中抽取；"
                               "关闭时管道内所有启用行都可随机。推荐线性接线："
                               "Power Loader → Normalizer → Selector（直接读取 Normalizer 的 LORA_PIPE 锁定信息）；"
                               "或 Power Loader → Selector（无 Normalizer）。",
                }),
                "remove_unselected_loras": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "默认 false：保留所有未抽中的 LoRA（抽中行随机强度，其余行保持基线强度）。"
                               "true：删除未抽中的 LoRA，仅保留随机抽中的行 + Normalizer 排除行"
                               "（exclude_lora_N_toggle 关闭的行不算排除，未抽中会被删除）；"
                               "无排除行时只保留随机抽中的行。",
                }),
                "lora_count": ("INT", {
                    "default": 1, "min": 0, "max": cls.MAX_RANDOM_LORAS, "step": 1,
                    "tooltip": "随机选择的 LoRA 数量（0–50）；候选不足时全部选中并给出 warning。"
                               "每个槽位 i 使用 Model{i}S~Model{i}E 作为强度范围。",
                }),
                "rounding": (list(RANDOM_STRENGTH_ROUNDING_OPTIONS), {
                    "default": DEFAULT_RANDOM_ROUNDING,
                    "tooltip": "随机模型强度的小数位：整数 / 1位小数点 / 2位小数点 / 3位小数点"
                               "（对均匀采样值四舍五入，半进位）。",
                }),
                "random_seed": ("INT", {
                    "default": 0, "min": 0, "max": 2147483647, "step": 1,
                    "tooltip": "0 = 每次运行重新随机（INFO 打印实际 seed，也可用 SEED 输出）；"
                               ">0 = 固定种子，结果可复现。",
                }),
            },
            # 动态范围行由前端按 lora_count 创建：model_1_s / model_1_e ...，
            # 这里用通配 optional 接受这些动态输入。
            "optional": _FlexibleLoraInputs({}),
            "hidden": {
                "prompt": "PROMPT",
                "my_unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("MODEL", "ED_LORA_PIPE", "STRING", "STRING", "STRING")
    RETURN_NAMES = ("MODEL", "LORA_PIPE", "INFO", "SEED", "SELECTED")
    FUNCTION = "select_random"
    CATEGORY = "Efficiency Nodes/Loaders"
    DESCRIPTION = (
        "从上游 ED_LORA_PIPE 的启用栈中随机选择 lora_count 个 LoRA，"
        "每个槽位在 Model{i}S~Model{i}E 间随机模型强度并按整数/1/2/3位小数四舍五入；"
        "线性接在 LoRA Weight Normalizer ED 之后时（Normalizer → Selector），"
        "自动读取其 LORA_PIPE 锁定信息：排除行不参与随机并保留归一化后的固定强度，"
        "其他行保留管道强度作为基线；use_normalizer_excludes 关闭时全部启用行可随机。"
        "apply_normalizer=True 时（同 XY Sweep 开关）把随机覆盖后的栈重新按 LoRA Weight Normalizer ED 映射"
        "（线性接在 Normalizer 之后时用锁元数据里的归一化前原强度重建栈，选中行以随机强度覆盖，"
        "因此 min_strength_map / target_weight 会真实映射随机强度；排除行不重复乘倍率）。"
        "输出已应用随机 LoRA 的 MODEL、新 LORA_PIPE、INFO、本次实际使用的 SEED (STRING，可直接拼接文件名/显示) "
        "与抽中行强度列表 SELECTED (STRING，name: strength 每行一条)。"
    )

    @staticmethod
    def _lora_path(name):
        if os.path.isabs(str(name)):
            return str(name)
        return folder_paths.get_full_path_or_raise("loras", name)

    def _load_lora_file(self, name):
        return comfy.utils.load_torch_file(self._lora_path(name), safe_load=True)

    def _apply_one(self, model, name, strength_model):
        if os.path.isabs(str(name)):
            lora = self._load_lora_file(name)
            model_out, _ = comfy.sd.load_lora_for_models(model, None, lora, strength_model, 0.0)
            return model_out
        model_out, _ = nodes.LoraLoader().load_lora(model, None, name, strength_model, 0.0)
        return model_out

    @staticmethod
    def _trace_upstream(prompt, start_id):
        """Breadth-first upstream walk over prompt links.

        Returns ``(ancestors, power_loader_roots, distance)`` where ``distance``
        maps ancestor node ids to their shortest edge distance from ``start_id``.
        """
        if not isinstance(prompt, dict):
            return set(), set(), {}
        start = str(start_id)
        node = prompt.get(start)
        if not isinstance(node, dict):
            return set(), set(), {}
        ancestors = set()
        roots = set()
        distance = {}
        queue = []
        for value in (node.get("inputs") or {}).values():
            if isinstance(value, (list, tuple)) and value:
                upstream = str(value[0])
                if upstream in prompt and upstream != start:
                    queue.append((upstream, 1))
        index = 0
        while index < len(queue):
            node_id, depth = queue[index]
            index += 1
            if node_id in distance and distance[node_id] <= depth:
                continue
            distance[node_id] = depth
            ancestors.add(node_id)
            current = prompt.get(node_id) or {}
            if "Power Lora Loader" in str(current.get("class_type", "")):
                roots.add(node_id)
            for value in (current.get("inputs") or {}).values():
                if isinstance(value, (list, tuple)) and value:
                    upstream = str(value[0])
                    if upstream in prompt and upstream != node_id:
                        queue.append((upstream, depth + 1))
        return ancestors, roots, distance

    @classmethod
    def _find_connected_normalizer(cls, prompt, my_unique_id):
        """Find the Normalizer related to this selector's pipe (legacy fallback).

        Linear wiring (Normalizer upstream, pipe carries ``ed_locks``) is
        handled before this helper; this fallback supports older saved graphs:
        Normalizer downstream of the selector or sharing the same Power Loader.

        Returns ``(node_id, relation)`` where relation is ``"downstream"``,
        ``"upstream"`` or ``"sibling"``; ``(None, None)`` when none is related.
        """
        if not isinstance(prompt, dict) or my_unique_id is None:
            return None, None
        selector_id = str(my_unique_id)
        own = prompt.get(selector_id)
        if not isinstance(own, dict):
            return None, None
        own_pipe = (own.get("inputs") or {}).get("lora_pipe")
        if not (isinstance(own_pipe, (list, tuple)) and own_pipe
                and str(own_pipe[0]) in prompt):
            return None, None
        own_origin = str(own_pipe[0])
        sel_ancestors, sel_roots, _ = cls._trace_upstream(prompt, selector_id)

        def _id_key(item):
            try:
                return (0, int(item))
            except (TypeError, ValueError):
                return (1, item)

        downstream = []
        upstream = []
        siblings = []
        for node_id, node in prompt.items():
            if not isinstance(node, dict):
                continue
            if str(node.get("class_type", "")) != "LoRA Weight Normalizer 💬ED":
                continue
            nid = str(node_id)
            norm_pipe = (node.get("inputs") or {}).get("lora_pipe")
            if not (isinstance(norm_pipe, (list, tuple)) and norm_pipe
                    and str(norm_pipe[0]) in prompt):
                continue
            norm_ancestors, norm_roots, norm_dist = cls._trace_upstream(prompt, nid)
            if selector_id in norm_ancestors:
                downstream.append((nid, norm_dist.get(selector_id, 9999)))
            elif nid in sel_ancestors:
                upstream.append(nid)
            elif str(norm_pipe[0]) == own_origin or (sel_roots & norm_roots):
                siblings.append(nid)
        if downstream:
            downstream.sort(key=lambda item: (item[1], _id_key(item[0])))
            return downstream[0][0], "downstream"
        if upstream:
            upstream.sort(key=_id_key)
            return upstream[-1], "upstream"
        if siblings:
            siblings.sort(key=_id_key)
            return siblings[-1], "sibling"
        return None, None

    def select_random(self, lora_pipe, apply_normalizer=False,
                      use_normalizer_excludes=DEFAULT_USE_NORMALIZER_EXCLUDES,
                      remove_unselected_loras=False,
                      lora_count=1, rounding=DEFAULT_RANDOM_ROUNDING, random_seed=0,
                      prompt=None, my_unique_id=None, **kwargs):
        original_pipe = lora_pipe
        pipe = _resolve_ed_lora_pipe(lora_pipe)
        if not isinstance(pipe, EDLoraPipe):
            raise ValueError(
                "LoRA Random Selector ED 未收到有效的 ED_LORA_PIPE；"
                "请连接 Power Lora Loader ED 或 LoRA Weight Normalizer ED 的 LORA_PIPE 输出，"
                f"收到类型={type(original_pipe).__name__}。"
            )
        base_model = getattr(pipe, "base_model", None)
        if base_model is None:
            raise ValueError(
                "LoRA Random Selector ED 的 lora_pipe.base_model 为空；"
                "请确认 Power Lora Loader ED 的 MODEL 输入已连接。"
            )

        count, rows = parse_random_range_rows(
            lora_count, kwargs, max_rows=self.MAX_RANDOM_LORAS
        )

        apply_norm = bool(apply_normalizer)
        excluded_keys = []
        excluded_multipliers = {}
        excluded_rounding = "关闭"
        normalizer_excluded_names = []
        unknown_excludes = []
        normalizer_source = None
        normalizer_relation = None
        normalizer_pipe_lock = False
        baseline_strengths = {}
        baseline_source = "Power Loader ED (source strengths)"
        preserve_fixed_source = False
        norm_cfg = None
        norm_multipliers = {}
        norm_unknown_excludes = []

        # 1) 线性推荐接线：上游 LoRA Weight Normalizer ED 的 LORA_PIPE 附带 ed_locks
        #    锁定元数据（已归一化/已应用排除倍率）。
        pipe_locks = getattr(pipe, "ed_locks", None)
        pipe_locks_valid = isinstance(pipe_locks, dict) and str(pipe_locks.get("mode", "")) in ("normalize", "blend")

        connected_id = None
        cfg = None
        if pipe_locks_valid:
            normalizer_pipe_lock = True
            locked_keys = [str(key) for key in (pipe_locks.get("excluded_keys") or [])]
            locked_names = [str(name) for name in (pipe_locks.get("excluded_names") or [])]
            source_node = pipe_locks.get("source_node")
            normalizer_source = None if source_node in (None, "") else str(source_node)
            excluded_keys = locked_keys
            normalizer_excluded_names = list(locked_names)
            baseline_strengths = {
                normalize_name(name): float(strength)
                for name, strength, _clip in pipe.stack
            }
            if normalizer_source:
                baseline_source = (
                    f"LoRA Weight Normalizer #{normalizer_source} "
                    "(normalized LORA_PIPE strengths)"
                )
            else:
                baseline_source = "LoRA Weight Normalizer (normalized LORA_PIPE strengths)"
            if use_normalizer_excludes:
                print(
                    f"[ED-CORE] LoRA Random Selector normalizer_excludes=True "
                    f"pipe_lock=True locked_normalizer=#{normalizer_source} "
                    f"excluded={locked_names}"
                )
            else:
                print(
                    "[ED-CORE] LoRA Random Selector normalizer_excludes=False "
                    f"pipe_lock=True (all pipe rows eligible); baseline={baseline_source}"
                )
        else:
            # 2) 旧接线兜底：Power Loader → Selector 且 Normalizer 在旁路/下游/上游但管道无锁信息。
            connected_id, normalizer_relation = self._find_connected_normalizer(
                prompt, my_unique_id
            )
            if connected_id is not None:
                cfg = extract_normalizer_config(prompt, source_node=connected_id)
            elif my_unique_id is None:
                # 直接调用（单元测试 / 脚本）未提供选择器节点 id 时的兼容回退。
                cfg = extract_normalizer_config(prompt)
                normalizer_relation = "sibling" if cfg else None
            else:
                cfg = None

        # apply_normalizer=True：读取工作流 Normalizer 配置（与 XY Sweep 相同方式，
        # 支持 Normalizer 与 Selector 同源 / 任一顺序，或仅作为配置节点留在图中）。
        if apply_norm:
            if cfg is None and prompt is not None:
                if normalizer_source:
                    cfg = extract_normalizer_config(prompt, source_node=normalizer_source)
                if cfg is None:
                    cfg = extract_normalizer_config(prompt)
            if cfg is not None:
                bound = bind_normalizer_config(
                    cfg,
                    stack=pipe.stack,
                    available_loras=getattr(pipe, "available_loras", []),
                )
                norm_cfg = dict(bound)
                norm_source = bound.get("source_node")
                norm_unknown_excludes = list(bound.get("unknown_exclude_rows") or [])
                excluded_keys = list(bound.get("excluded_keys") or [])
                normalizer_excluded_names = list(bound.get("excluded_names") or [])
                if not normalizer_source:
                    normalizer_source = norm_source
                # 若输入管道已由 Normalizer 输出（锁元数据/已归一化），排除倍率已经应用过，
                # 这里再映射时倍率按 1.0 避免重复相乘。
                if pipe_locks_valid:
                    norm_multipliers = {str(key): 1.0 for key in excluded_keys}
                else:
                    norm_multipliers = dict(bound.get("excluded_multipliers") or {})
                norm_cfg["excluded_multipliers"] = dict(norm_multipliers)
                # apply_normalizer=True 的基线：若输入管道来自上游 Normalizer（带 ed_locks），
                # 优先使用锁里记录的 **pre-normalization 原强度**（source_strengths）重建
                # “如果把随机强度直接交给 Power Loader，Normalizer 会算出什么”的映射；
                # 否则 pipe.stack 已是归一化后的值，min_strength_map 的锚点会等于映射值，
                # 导致 factor 恒为 1.0、随机强度原样落下（apply_normalizer 形同虚设）。
                # 排除行保持在管道中已应用（锁定）的强度，倍率按 1.0 不重复乘。
                lock_sources = pipe_locks.get("source_strengths") if pipe_locks_valid else None
                lock_excluded = pipe_locks.get("excluded_strengths") if pipe_locks_valid else None
                source_baseline = {}
                matched_sources = 0
                if isinstance(lock_sources, dict) and lock_sources:
                    for name, strength, _clip in pipe.stack:
                        key = normalize_name(name)
                        if key in excluded_keys:
                            locked_value = (
                                lock_excluded.get(key)
                                if isinstance(lock_excluded, dict) else None
                            )
                            try:
                                value = (
                                    float(locked_value)
                                    if locked_value is not None else float(strength)
                                )
                            except (TypeError, ValueError):
                                value = float(strength)
                            if not math.isfinite(value):
                                value = float(strength)
                            source_baseline[key] = value
                            continue
                        raw_source = lock_sources.get(key)
                        try:
                            value = float(raw_source) if raw_source is not None else None
                        except (TypeError, ValueError):
                            value = None
                        if value is not None and math.isfinite(value):
                            source_baseline[key] = value
                            matched_sources += 1
                        else:
                            source_baseline[key] = float(strength)
                if matched_sources:
                    baseline_strengths = source_baseline
                    baseline_source = (
                        f"LoRA Weight Normalizer #{norm_source} "
                        "(apply_normalizer=True; pre-normalization Power Loader source strengths)"
                    )
                    print(
                        "[ED-CORE] LoRA Random Selector apply_normalizer uses pre-normalization "
                        f"source strengths from LORA_PIPE lock metadata "
                        f"(rows={len(source_baseline)}, matched={matched_sources})"
                    )
                else:
                    baseline_strengths = {
                        normalize_name(name): float(strength)
                        for name, strength, _clip in pipe.stack
                    }
                    baseline_source = (
                        f"LoRA Weight Normalizer #{norm_source} "
                        "(apply_normalizer=True; pipe strengths; source lock metadata unavailable)"
                    )
                    if pipe_locks_valid:
                        print(
                            "[ED-CORE] LoRA Random Selector apply_normalizer: LORA_PIPE lock has no "
                            "source_strengths (older Normalizer output); mapping on pipe strengths"
                        )
                print(
                    f"[ED-CORE] LoRA Random Selector apply_normalizer=True source=#{norm_source} "
                    f"mode={bound.get('mode')} min_map={float(bound.get('min_strength_map', 0.0)):.2f} "
                    f"target={float(bound.get('target_weight', 1.0)):.2f} "
                    f"rounding_norm={bound.get('rounding_normalize')} "
                    f"rounding_excl={bound.get('rounding_exclude')} "
                    f"excluded={bound.get('excluded_names')} "
                    f"multipliers={norm_multipliers} pipe_lock={pipe_locks_valid}"
                )
                if norm_unknown_excludes:
                    print(
                        "[ED-CORE] LoRA Random Selector apply_normalizer unknown exclude rows ignored: "
                        f"{norm_unknown_excludes}"
                    )
            else:
                print(
                    "[ED-CORE] LoRA Random Selector apply_normalizer=True but no LoRA Weight "
                    "Normalizer ED node found in prompt; falling back to random-only behavior"
                )
                apply_norm = False

        # 无锁路径且未启用 apply_normalizer：沿用旧接线基线逻辑。
        if not pipe_locks_valid and not apply_norm:
            if cfg is None:
                if use_normalizer_excludes:
                    print(
                        "[ED-CORE] LoRA Random Selector use_normalizer_excludes=True but no "
                        "connected LoRA Weight Normalizer 💬ED node found; all pipe "
                        "LoRAs are eligible and keep source strengths"
                    )
            else:
                bound = bind_normalizer_config(
                    cfg,
                    stack=pipe.stack,
                    available_loras=getattr(pipe, "available_loras", []),
                )
                excluded_keys = list(bound.get("excluded_keys") or [])
                normalizer_excluded_names = list(bound.get("excluded_names") or [])
                unknown_excludes = list(bound.get("unknown_exclude_rows") or [])
                normalizer_source = bound.get("source_node")

                if normalizer_relation == "upstream":
                    baseline_strengths = {
                        normalize_name(name): float(strength)
                        for name, strength, _clip in pipe.stack
                    }
                    baseline_source = (
                        f"LoRA Weight Normalizer #{normalizer_source} "
                        "(upstream normalized pipe strengths)"
                    )
                elif normalizer_relation == "downstream":
                    excluded_multipliers = dict(bound.get("excluded_multipliers") or {})
                    excluded_rounding = bound.get("rounding_exclude", "关闭")
                    baseline_strengths = {}
                    preserve_fixed_source = True
                    baseline_source = (
                        f"Power Loader ED (source strengths; LoRA Weight Normalizer "
                        f"#{normalizer_source} downstream will normalize)"
                    )
                    print(
                        f"[ED-CORE] LoRA Random Selector connected Normalizer #{normalizer_source} "
                        "is downstream; non-selected rows keep Power Loader source strengths"
                    )
                else:
                    excluded_multipliers = dict(bound.get("excluded_multipliers") or {})
                    excluded_rounding = bound.get("rounding_exclude", "关闭")
                    nplan = build_cell_normalizer_plan(pipe.stack, bound)
                    if nplan.get("mode") == "normalize":
                        baseline_strengths = {
                            normalize_name(item["name"]): float(item["applied"])
                            for item in nplan.get("items", [])
                        }
                        baseline_source = (
                            f"LoRA Weight Normalizer #{normalizer_source} "
                            "(normalize applied strengths)"
                        )
                    else:
                        baseline_strengths = {
                            normalize_name(item["name"]): float(item["applied"])
                            for item in nplan.get("items", [])
                            if item.get("excluded")
                        }
                        baseline_source = (
                            f"LoRA Weight Normalizer #{normalizer_source} "
                            "(blend: fixed excluded rows; other rows Power Loader source strengths)"
                        )
                        print(
                            "[ED-CORE] LoRA Random Selector connected Normalizer is in blend mode; "
                            "non-excluded rows keep Power Loader source strengths"
                        )
                if use_normalizer_excludes:
                    print(
                        f"[ED-CORE] LoRA Random Selector normalizer_excludes=True "
                        f"connected_normalizer=#{normalizer_source} "
                        f"relation={normalizer_relation} excluded={normalizer_excluded_names}"
                    )
                else:
                    print(
                        f"[ED-CORE] LoRA Random Selector normalizer_excludes=False "
                        f"(all enabled LoRAs eligible); baseline={baseline_source}"
                    )
                if unknown_excludes:
                    print(
                        "[ED-CORE] LoRA Random Selector unknown normalizer exclude rows ignored: "
                        f"{unknown_excludes}"
                    )

        candidate_excluded_keys = excluded_keys if use_normalizer_excludes else []
        plan = build_random_selection_plan(
            pipe.stack, count, rows,
            excluded_keys=candidate_excluded_keys,
            excluded_multipliers=excluded_multipliers,
            excluded_rounding=excluded_rounding,
            baseline_strengths=baseline_strengths,
            fixed_excluded_keys=excluded_keys,
            remove_unselected=bool(remove_unselected_loras),
            preserve_fixed_source=preserve_fixed_source,
            rounding=rounding,
            seed=random_seed,
            max_rows=self.MAX_RANDOM_LORAS,
        )
        plan["normalizer_excludes_enabled"] = bool(use_normalizer_excludes)
        plan["normalizer_source"] = normalizer_source
        plan["normalizer_relation"] = normalizer_relation
        plan["normalizer_pipe_lock"] = bool(normalizer_pipe_lock)
        plan["normalizer_excluded_names"] = list(normalizer_excluded_names)
        plan["normalizer_unknown_excludes"] = unknown_excludes
        plan["baseline_source"] = baseline_source
        plan["apply_normalizer"] = bool(apply_norm)

        # apply_normalizer=True：在随机覆盖后的栈上应用工作流 Normalizer 的映射。
        normalizer_plan = None
        pre_norm_stack = None
        selected_final_map = {}
        if apply_norm and norm_cfg is not None:
            pre_norm_stack = [
                (str(name), float(strength), 0.0)
                for name, strength, _clip in plan.get("output_stack", [])
            ]
            normalizer_plan = build_normalizer_plan(
                pre_norm_stack,
                mode=norm_cfg.get("mode", "normalize"),
                target_weight=norm_cfg.get("target_weight", 1.0),
                excluded_keys=norm_cfg.get("excluded_keys", ()),
                rounding_normalize=norm_cfg.get("rounding_normalize", "关闭"),
                rounding_exclude=norm_cfg.get("rounding_exclude", "关闭"),
                excluded_multipliers=norm_multipliers,
                min_strength_map=norm_cfg.get("min_strength_map", 0.0),
            )
            plan["apply_normalizer_source"] = norm_cfg.get("source_node")
            plan["apply_normalizer_mode"] = normalizer_plan["mode"]
            plan["apply_normalizer_applied_total"] = normalizer_plan["applied_total"]
            plan["apply_normalizer_excluded_final"] = normalizer_plan["excluded_final_total"]
            if normalizer_plan["mode"] == "normalize":
                selected_final_map = {
                    normalize_name(item["name"]): float(item["applied"])
                    for item in normalizer_plan.get("items", [])
                }
            print(
                f"[ED-CORE] LoRA Random Selector apply_normalizer plan "
                f"source=#{norm_cfg.get('source_node')} mode={normalizer_plan['mode']} "
                f"factor={normalizer_plan['factor']:.4f} "
                f"applied_total={normalizer_plan['applied_total']:.4f} "
                f"excluded_final={normalizer_plan['excluded_final_total']:.4f}"
            )

        print(
            f"[ED-CORE] LoRA Random Selector seed={plan['seed']} requested={count} "
            f"candidates={plan['candidate_count']} "
            f"filtered_by_normalizer={len(plan['filtered_excluded_names'])} "
            f"preserved_other={plan.get('preserved_count', 0)} "
            f"fixed_excluded={plan.get('fixed_count', 0)} "
            f"removed={plan.get('removed_count', 0)} "
            f"remove_unselected={bool(remove_unselected_loras)} "
            f"apply_normalizer={bool(normalizer_plan is not None)} "
            f"baseline={baseline_source} "
            f"normalizer_excludes={bool(use_normalizer_excludes)} "
            f"pipe_lock={bool(normalizer_pipe_lock)} "
            f"rounding={plan['rounding']} pipe={pipe.fingerprint}"
        )
        report = format_random_report(plan)
        if normalizer_plan is not None:
            report += (
                "\n\n--- apply_normalizer=True (LoRA Weight Normalizer mapping) ---\n"
                + format_normalizer_report(
                    normalizer_plan,
                    norm_unknown_excludes if not pipe_locks_valid else unknown_excludes,
                )
            )
        print(report)

        if normalizer_plan is not None:
            mode = normalizer_plan["mode"]
            final_stack = normalizer_pipe_stack(normalizer_plan, pre_norm_stack)
            model_out = base_model
            applied_rows = []
            if mode == "normalize":
                for name, strength, _clip in final_stack:
                    strength = float(strength)
                    if strength == 0.0:
                        print(f"  [ED-RAND] skip zero-strength row: {name}")
                        continue
                    model_out = self._apply_one(model_out, name, strength)
                    applied_rows.append((name, strength))
            else:
                for item in normalizer_plan.get("items", []):
                    if not item.get("excluded"):
                        continue
                    strength = float(item.get("applied", 0.0))
                    if strength == 0.0:
                        print(f"  [ED-RAND] skip zero-strength excluded row: {item['name']}")
                        continue
                    model_out = self._apply_one(model_out, item["name"], strength)
                    applied_rows.append((item["name"], strength))
                if normalizer_plan.get("blend_rows"):
                    merged = LoRAWeightNormalizerED._blend_loras(normalizer_plan["blend_rows"])
                    if merged:
                        model_out, _ = comfy.sd.load_lora_for_models(
                            model_out, None, merged,
                            normalizer_plan["applied_target_weight"], 0.0,
                        )
                        applied_rows.append(("<blend>", float(normalizer_plan["applied_target_weight"])))
            new_stack = [
                (str(name), float(strength), 0.0)
                for name, strength, _clip in final_stack
            ]
            new_pipe = EDLoraPipe(
                pipe.base_model, pipe.base_clip, model_out, pipe.base_clip, new_stack,
                available_loras=getattr(pipe, "available_loras", []),
            )
            new_pipe.ed_locks = normalizer_pipe_locks(
                normalizer_plan, source_node=norm_cfg.get("source_node")
            )
            if mode == "normalize" and selected_final_map:
                selected_lines = []
                for item in plan.get("selected", []):
                    key = normalize_name(item["name"])
                    if key in selected_final_map:
                        selected_lines.extend(
                            format_lora_metadata_lines([(item["name"], selected_final_map[key])])
                        )
                selected_text = "\n".join(selected_lines)
            else:
                selected_text = format_random_selected_loras(plan)
            print(
                f"[ED-CORE] LoRA Random Selector applied seed={plan['seed']} "
                f"apply_normalizer=True mode={mode} "
                f"applied_rows={[(name, round(strength, 4)) for name, strength in applied_rows]} "
                f"selected_final={selected_text!r} kept_stack={len(new_stack)} "
                f"pipe_fingerprint={new_pipe.fingerprint}"
            )
            return (model_out, new_pipe, report, str(int(plan["seed"])), selected_text)

        # 未启用 apply_normalizer：沿用原有应用逻辑。
        model_out = base_model
        for name, strength, _clip in plan.get("apply_rows", []):
            strength = float(strength)
            if strength == 0.0:
                print(f"  [ED-RAND] skip zero-strength row: {name}")
                continue
            model_out = self._apply_one(model_out, name, strength)

        new_stack = [
            (str(name), float(strength), 0.0)
            for name, strength, _clip in plan.get("output_stack", [])
        ]
        new_pipe = EDLoraPipe(
            pipe.base_model, pipe.base_clip, model_out, pipe.base_clip, new_stack,
            available_loras=getattr(pipe, "available_loras", []),
        )
        if pipe_locks_valid:
            # 随机覆盖后管道强度已变化：source_strengths 更新为本次输出栈的强度，
            # 排除行锁定强度保持上游 Normalizer 的已应用值，供下游再次 apply_normalizer 使用。
            new_pipe.ed_locks = {
                "source_node": pipe_locks.get("source_node"),
                "mode": pipe_locks.get("mode"),
                "excluded_keys": list(pipe_locks.get("excluded_keys") or []),
                "excluded_names": list(pipe_locks.get("excluded_names") or []),
                "excluded_strengths": dict(pipe_locks.get("excluded_strengths") or {}),
                "source_strengths": {
                    normalize_name(name): float(strength)
                    for name, strength, _clip in new_stack
                },
            }
        print(
            f"[ED-CORE] LoRA Random Selector applied "
            f"seed={plan['seed']} "
            f"selected={[item['name'] for item in plan['selected']]} "
            f"strengths={[item['strength'] for item in plan['selected']]} "
            f"preserved_other={plan.get('preserved_count', 0)} "
            f"fixed={[(item['name'], item['applied']) for item in plan.get('fixed', [])]} "
            f"removed={[item['name'] for item in plan.get('removed', [])]} "
            f"kept_stack={len(new_stack)} pipe_fingerprint={new_pipe.fingerprint}"
        )
        selected_text = format_random_selected_loras(plan)
        return (model_out, new_pipe, report, str(int(plan["seed"])), selected_text)

NODE_CLASS_MAPPINGS = {
    #ED
    "Context Big 💬ED": ContextBig_ED,
    # Compatibility alias lets saved workflows load after rgthree is disabled.
    "Context Big (rgthree)": ContextBig_ED,
    "Efficient Loader 💬ED": EfficientLoader_ED,
    "KSampler (Efficient) 💬ED": KSampler_ED,
    "KSampler Text 💬ED": KSamplerTEXT_ED,    
    "Load Image 💬ED": LoadImage_ED,
    "Load Image with LoRA Info 💬ED": LoadImageInfo_ED,
    "Save Image 🔔ED": SaveImage_ED,
    "Refiner Script 💬ED": Refiner_Script_ED,
    "Embedding Stacker 💬ED": Embedding_Stacker_ED,
    "Wildcard Encode 💬ED": WildcardEncode_ED,
    "LoRA Stacker 💬ED": LoRA_Stacker_ED,
    "Int Holder 💬ED": Int_Holder_ED,
    "Regional Stacker 💬ED": Regional_Stacker_ED,
    "Regional Processor 💬ED": Regional_Processor_ED,
    "Regional Script 💬ED": Regional_Script_ED,
    "Ext Model Input 💬ED": ExtModelInput_ED,
    "Context To BasicPipe": ContextToBasicPipe,
    "Context To DetailerPipe": ContextToDetailerPipe,
    "Get Booru Tag 💬ED": GetBooruTag_ED,
    "Simple Text 💬ED": SimpleText_ED,
    "TIPO Script 💬ED": TIPOScript_ED,
    # ED owns the XY script composer so Anima workflows do not require the
    # legacy efficiency-nodes plugin just to build the sampler script.
    "XY Plot": EDXYPlot,
    "XY Input: LoRA Sweep 💬ED": EDLoraSweep,
    # ED 原生 LoRA 权重归一化：自动读取 Power Loader 的 LORA_PIPE 堆栈。
    "LoRA Weight Normalizer 💬ED": LoRAWeightNormalizerED,
    # ED 原生 LoRA 随机选择：读取 Power Loader 的 LORA_PIPE 启用栈并随机 LoRA/强度。
    "LoRA Random Selector 💬ED": LoRARandomSelectorED,
    
    "FaceDetailer 💬ED": FaceDetailer_ED,
    "MaskDetailer 💬ED": MaskDetailer_ED,
    "Detailer (SEGS) 💬ED": DetailerForEach_ED,
    "Ultimate SD Upscale 💬ED": UltimateSDUpscaleED,
    
    "SUPIR Model Loader 💬ED": SUPIR_Model_Loader_ED,
    "SUPIR Sampler 💬ED": SUPIR_Sampler_ED,
}

if PowerLoraLoaderStackED is not None:
    NODE_CLASS_MAPPINGS["Power Lora Loader 💬ED (LORA_STACK)"] = PowerLoraLoaderStackED

# Common XY input nodes are implemented locally so the ED loader/sampler and
# XY script composer remain usable when the legacy efficiency-nodes plugin is
# disabled.
NODE_CLASS_MAPPINGS.update(ED_XY_INPUT_MAPPINGS)
NODE_CLASS_MAPPINGS.update(ED_LEGACY_COMPAT_MAPPINGS)
NODE_CLASS_MAPPINGS.update(ED_LEGACY_PIPELINE_MAPPINGS)
NODE_CLASS_MAPPINGS.update(ED_LEGACY_XY_MAPPINGS)
NODE_CLASS_MAPPINGS.update(KREA2_NAG_ED_MAPPINGS)



