"""
@author: NyaamZ
@title: Efficiency Nodes ExtendeD
@nickname: Efficiency Nodes ED
@description: Expansion of Efficiency Nodes for ComfyUI. Significant UX improvements.
"""

import os
import subprocess
import importlib.util
import folder_paths
import shutil
import sys
import traceback

from .server_ED import *

from  .efficiency_nodes_ED import NODE_CLASS_MAPPINGS

WEB_DIRECTORY = "js"

CC_VERSION = 2.0
# Keep the ComfyUI custom-node export contract explicit.  Older revisions
# listed this name in __all__ without defining it, which breaks star imports.
NODE_DISPLAY_NAME_MAPPINGS = {
    # Keep the class keys stable for saved workflows while making the two
    # distinct LoRA loading semantics visible in the node search/canvas.
    "XY Input: LoRA Sweep 💬ED": "XY Input: LoRA Sweep (ED)",
    "XY Input: LoRA Plot": "XY Input: LoRA Plot (Legacy Overlay)",
    "Power Lora Loader 💬ED (LORA_STACK)": "Power Lora Loader ED (LORA_STACK)",
    "LoRA Weight Normalizer 💬ED": "LoRA Weight Normalizer ED",
    "LoRA Random Selector 💬ED": "LoRA Random Selector ED",
    "Load Image with LoRA Info 💬ED": "Load Image with LoRA Info ED",
    "XY Plot": "XY Plot (ED)",
    "Krea2NormalizedAttentionGuidance 💬ED": "Krea2 Normalized Attention Guidance ED",
}

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS', 'CC_VERSION']
NOT_NODES = ['server_ED']
