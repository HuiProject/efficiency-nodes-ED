"""ED-owned Krea2 Normalized Attention Guidance node.

The attention implementation lives in ``krea2_nag_ed_core`` so this node does
not import or discover the standalone ComfyUI-Krea2-NAG plugin at runtime.
The node exposes the ED-compatible CONTEXT first and the patched MODEL second.
The context input remains optional at the Python boundary so model-only legacy
workflows continue to execute; the ED frontend reorders the visible socket.
"""

from __future__ import annotations

from functools import partial

import comfy.patcher_extension
from comfy.ldm.krea2.model import SingleStreamDiT

try:
    from .krea2_nag_ed_core import (
        Krea2NAGState,
        _nag_is_active,
        krea2_nag_wrapper,
    )
except ImportError:
    from krea2_nag_ed_core import (
        Krea2NAGState,
        _nag_is_active,
        krea2_nag_wrapper,
    )


WRAPPER_KEY = "efficiency_nodes_ed_krea2_normalized_attention_guidance"


def _diffusion_wrappers(model):
    wrappers = getattr(model, "wrappers", {})
    return wrappers.get(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, {})


def _validate_krea2(model):
    diffusion_model = model.model.diffusion_model
    original_model = getattr(diffusion_model, "_orig_mod", diffusion_model)
    if not isinstance(original_model, SingleStreamDiT):
        raise ValueError(
            "Krea2 Normalized Attention Guidance requires SingleStreamDiT, "
            f"got {type(original_model)}"
        )


def _make_state(nag_negative, phi, tau, alpha, sigma_start, sigma_end):
    if not nag_negative:
        raise ValueError("nag_negative conditioning is empty.")
    if sigma_start < sigma_end:
        raise ValueError("sigma_start must be greater than or equal to sigma_end.")
    return Krea2NAGState(
        negative_context=nag_negative[0][0],
        phi=float(phi),
        tau=float(tau),
        alpha=float(alpha),
        sigma_start=float(sigma_start),
        sigma_end=float(sigma_end),
    )


def _context_model(context):
    if isinstance(context, dict):
        return context.get("model")
    return None


def _context_with_model(context, model):
    result = dict(context) if isinstance(context, dict) else {}
    result["model"] = model
    return result


class Krea2NormalizedAttentionGuidance_ED:
    """Apply Krea2 NAG and optionally carry the patched model in ED CONTEXT."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "nag_negative": ("CONDITIONING",),
                "phi": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "tau": ("FLOAT", {"default": 2.5, "min": 0.01, "max": 20.0, "step": 0.05}),
                "alpha": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.01}),
                "sigma_start": ("FLOAT", {"default": 1000.0, "min": 0.0, "max": 1000.0, "step": 0.1}),
                "sigma_end": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.1}),
            },
            "optional": {
                "context": ("RGTHREE_CONTEXT",),
                "model": ("MODEL",),
            },
        }

    # CONTEXT is first for the ED graph contract; MODEL remains available at
    # output 1 for downstream model consumers.
    RETURN_TYPES = ("RGTHREE_CONTEXT", "MODEL")
    RETURN_NAMES = ("CONTEXT", "model")
    FUNCTION = "patch"
    CATEGORY = "Efficiency Nodes/Guidance"
    DESCRIPTION = (
        "ED-owned Krea2 NAG. CONTEXT is the first output and MODEL is the second; "
        "connect exactly one of the optional CONTEXT or MODEL source inputs."
    )

    def patch(
        self,
        nag_negative,
        phi,
        tau,
        alpha,
        sigma_start,
        sigma_end,
        model=None,
        context=None,
    ):
        has_model = model is not None
        has_context = context is not None
        if has_model == has_context:
            raise ValueError(
                "Krea2 NAG ED requires exactly one source: connect either "
                "MODEL or CONTEXT, not both."
            )
        source_kind = "MODEL" if has_model else "CONTEXT"
        source_model = model if has_model else _context_model(context)
        if source_model is None:
            raise ValueError(
                "Krea2 NAG ED received CONTEXT without context['model']; "
                "connect a valid ED CONTEXT or use MODEL instead."
            )
        _validate_krea2(source_model)
        wrappers = _diffusion_wrappers(source_model)
        if WRAPPER_KEY in wrappers:
            raise ValueError(
                "Krea2 NAG ED is already applied. Connect the unpatched model/context "
                "to this node instead of stacking it."
            )
        state = _make_state(
            nag_negative, phi, tau, alpha, sigma_start, sigma_end
        )

        patched = source_model.clone()
        patched.remove_wrappers_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY
        )
        patched.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            WRAPPER_KEY,
            partial(krea2_nag_wrapper, state=state),
        )
        output_context = _context_with_model(context, patched)
        print(
            "[ED-CORE] Krea2 NAG model patched "
            f"source={source_kind} context_in={isinstance(context, dict)} "
            "patcher_clone=True model_reload=False context_out=True "
            f"phi={float(phi):g} tau={float(tau):g} alpha={float(alpha):g}"
        )
        return (output_context, patched)


NODE_CLASS_MAPPINGS = {
    "Krea2NormalizedAttentionGuidance 💬ED": Krea2NormalizedAttentionGuidance_ED,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2NormalizedAttentionGuidance 💬ED": "Krea2 Normalized Attention Guidance ED",
}
