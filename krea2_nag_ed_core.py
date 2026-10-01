from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from einops import rearrange

import comfy.ldm.common_dit
import comfy.utils
from comfy.ldm.flux.layers import timestep_embedding
from comfy.ldm.flux.math import apply_rope
from comfy.ldm.modules.attention import optimized_attention_masked

try:
    from .krea2_nag_math_ed import guide_attention_tail, normalized_attention_guidance
except ImportError:
    from krea2_nag_math_ed import guide_attention_tail, normalized_attention_guidance


@dataclass(frozen=True)
class Krea2NAGState:
    negative_context: torch.Tensor
    phi: float
    tau: float
    alpha: float
    sigma_start: float
    sigma_end: float
    # Sampling calls reuse the same text conditioning. Keeping this cache on
    # the wrapper state avoids rebuilding Qwen/Krea2 text features every step.
    text_cache: dict = field(default_factory=dict, compare=False, repr=False)


def _repeat_batch(tensor: torch.Tensor, batch: int) -> torch.Tensor:
    if tensor.shape[0] == batch:
        return tensor
    if tensor.shape[0] == 1:
        return tensor.expand(batch, *tensor.shape[1:])
    return comfy.utils.repeat_to_batch_size(tensor, batch)


def _nag_is_active(transformer_options: dict, state: Krea2NAGState) -> bool:
    if state.alpha == 0.0 or state.phi == 0.0:
        return False
    sigmas = transformer_options.get("sigmas")
    if sigmas is None:
        return True
    return bool(torch.all((sigmas >= state.sigma_end) & (sigmas <= state.sigma_start)).item())


def _raw_attention(attn, x, freqs, transformer_options, mask=None):
    q = rearrange(attn.wq(x), "B L (H D) -> B H L D", H=attn.heads)
    k = rearrange(attn.wk(x), "B L (H D) -> B H L D", H=attn.kvheads)
    v = rearrange(attn.wv(x), "B L (H D) -> B H L D", H=attn.kvheads)
    gate = attn.gate(x)
    q, k = attn.qknorm(q, k)
    if freqs is not None:
        q, k = apply_rope(q, k, freqs)
    if attn.kvheads != attn.heads:
        repeat = attn.heads // attn.kvheads
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    out = optimized_attention_masked(
        q,
        k,
        v,
        attn.heads,
        mask=mask,
        skip_reshape=True,
        transformer_options=transformer_options,
    )
    return out, gate


def _attention_parts(attn, text, image, text_freqs, image_freqs):
    """Project text and image tokens separately while sharing image tensors.

    Krea2 NAG uses identical image tokens for its positive and negative
    branches.  The image Q/K/V and gate therefore only need to be projected
    once; the caller can reuse them for two attention calls with different
    text K/V context.
    """
    q_text = rearrange(attn.wq(text), "B L (H D) -> B H L D", H=attn.heads)
    k_text = rearrange(attn.wk(text), "B L (H D) -> B H L D", H=attn.kvheads)
    v_text = rearrange(attn.wv(text), "B L (H D) -> B H L D", H=attn.kvheads)
    gate_text = attn.gate(text)

    q_image = rearrange(attn.wq(image), "B L (H D) -> B H L D", H=attn.heads)
    k_image = rearrange(attn.wk(image), "B L (H D) -> B H L D", H=attn.kvheads)
    v_image = rearrange(attn.wv(image), "B L (H D) -> B H L D", H=attn.kvheads)
    gate_image = attn.gate(image)

    q_text, k_text = attn.qknorm(q_text, k_text)
    q_image, k_image = attn.qknorm(q_image, k_image)
    if text_freqs is not None:
        q_text, k_text = apply_rope(q_text, k_text, text_freqs)
    if image_freqs is not None:
        q_image, k_image = apply_rope(q_image, k_image, image_freqs)

    if attn.kvheads != attn.heads:
        repeat = attn.heads // attn.kvheads
        k_text = k_text.repeat_interleave(repeat, dim=1)
        v_text = v_text.repeat_interleave(repeat, dim=1)
        k_image = k_image.repeat_interleave(repeat, dim=1)
        v_image = v_image.repeat_interleave(repeat, dim=1)

    return (
        q_text,
        k_text,
        v_text,
        gate_text,
        q_image,
        k_image,
        v_image,
        gate_image,
    )


def _shared_image_attention(
    attn,
    positive_text_pre,
    negative_text_pre,
    image_pre,
    positive_text_freqs,
    negative_text_freqs,
    image_freqs,
    transformer_options,
):
    """Run both branches while reusing the image projection work."""
    pos = _attention_parts(
        attn,
        positive_text_pre,
        image_pre,
        positive_text_freqs,
        image_freqs,
    )
    neg = _attention_parts(
        attn,
        negative_text_pre,
        image_pre,
        negative_text_freqs,
        image_freqs,
    )

    pos_q = torch.cat((pos[0], pos[4]), dim=2)
    pos_k = torch.cat((pos[1], pos[5]), dim=2)
    pos_v = torch.cat((pos[2], pos[6]), dim=2)
    pos_gate = torch.cat((pos[3], pos[7]), dim=1)
    neg_q = torch.cat((neg[0], neg[4]), dim=2)
    neg_k = torch.cat((neg[1], neg[5]), dim=2)
    neg_v = torch.cat((neg[2], neg[6]), dim=2)
    neg_gate = torch.cat((neg[3], neg[7]), dim=1)

    pos_raw = optimized_attention_masked(
        pos_q,
        pos_k,
        pos_v,
        attn.heads,
        skip_reshape=True,
        transformer_options=transformer_options,
    )
    neg_raw = optimized_attention_masked(
        neg_q,
        neg_k,
        neg_v,
        attn.heads,
        skip_reshape=True,
        transformer_options=transformer_options,
    )
    return pos_raw, pos_gate, neg_raw, neg_gate


def _tensor_cache_key(value):
    return (
        int(value.data_ptr()),
        tuple(value.shape),
        str(value.dtype),
        str(value.device),
        int(value.storage_offset()),
    )


def _can_batch_nag(positive_text, negative_text, image, positive_freqs, negative_freqs):
    """Return whether both attention branches can share one batch call."""
    if positive_text.ndim != negative_text.ndim or positive_text.ndim != 3:
        return False
    if positive_text.shape != negative_text.shape:
        return False
    if image.shape[0] != positive_text.shape[0]:
        return False
    if positive_freqs is None or negative_freqs is None:
        return positive_freqs is None and negative_freqs is None
    return positive_freqs.shape == negative_freqs.shape


def _nag_block(
    block,
    positive_text,
    negative_text,
    image,
    vec,
    positive_freqs,
    negative_freqs,
    phi,
    tau,
    alpha,
    transformer_options,
):
    """Run one Krea2 block with one shared image state.

    Both attention calls start with byte-identical image tokens. Consequently the
    image Q/K/V are identical and only the text K/V context changes.
    """
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    pos_len = positive_text.shape[1]
    neg_len = negative_text.shape[1]

    positive = torch.cat((positive_text, image), dim=1)
    negative = torch.cat((negative_text, image), dim=1)

    pos_pre = (1 + prescale) * block.prenorm(positive) + preshift
    neg_pre = (1 + prescale) * block.prenorm(negative) + preshift
    pos_raw, pos_gate = _raw_attention(block.attn, pos_pre, positive_freqs, transformer_options)
    neg_raw, neg_gate = _raw_attention(block.attn, neg_pre, negative_freqs, transformer_options)

    pos_image_raw = pos_raw[:, pos_len:]
    neg_image_raw = neg_raw[:, neg_len:]
    guided_image_raw = normalized_attention_guidance(
        pos_image_raw, neg_image_raw, phi=phi, tau=tau, alpha=alpha
    )

    pos_raw = torch.cat((pos_raw[:, :pos_len], guided_image_raw), dim=1)
    pos_attn = block.attn.wo(pos_raw * F.sigmoid(pos_gate))
    neg_text_attn = block.attn.wo(
        neg_raw[:, :neg_len] * F.sigmoid(neg_gate[:, :neg_len])
    )

    positive = positive + pregate * pos_attn
    negative_text = negative_text + pregate * neg_text_attn

    positive = positive + postgate * block.mlp(
        (1 + postscale) * block.postnorm(positive) + postshift
    )
    negative_text = negative_text + postgate * block.mlp(
        (1 + postscale) * block.postnorm(negative_text) + postshift
    )

    return positive[:, :pos_len], negative_text, positive[:, pos_len:]


def _nag_block_batched(
    block,
    positive_text,
    negative_text,
    image,
    vec,
    positive_freqs,
    negative_freqs,
    phi,
    tau,
    alpha,
    transformer_options,
):
    """Run positive/negative attention in one batch without changing NAG math.

    Krea2 NAG still needs both attention branches, but their Q/K/V projections
    and softmax can be submitted as one batch. This follows the same formulas
    as ``_nag_block`` and only changes kernel scheduling.
    """
    batch, text_len = positive_text.shape[:2]
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    pair_text = torch.cat((positive_text, negative_text), dim=0)
    pair_image = torch.cat((image, image), dim=0)
    pair = torch.cat((pair_text, pair_image), dim=1)
    pair_scale = torch.cat((prescale, prescale), dim=0)
    pair_shift = torch.cat((preshift, preshift), dim=0)
    pair_pre = (1 + pair_scale) * block.prenorm(pair) + pair_shift
    pair_freqs = None
    if positive_freqs is not None:
        pair_freqs = torch.cat((positive_freqs, negative_freqs), dim=0)

    pair_raw, pair_gate = _raw_attention(
        block.attn, pair_pre, pair_freqs, transformer_options
    )
    pos_raw, neg_raw = pair_raw.split(batch, dim=0)
    pos_gate, neg_gate = pair_gate.split(batch, dim=0)

    pos_image_raw = pos_raw[:, text_len:]
    neg_image_raw = neg_raw[:, text_len:]
    guided_image_raw = normalized_attention_guidance(
        pos_image_raw, neg_image_raw, phi=phi, tau=tau, alpha=alpha
    )
    pos_raw = torch.cat((pos_raw[:, :text_len], guided_image_raw), dim=1)
    pos_attn = block.attn.wo(pos_raw * F.sigmoid(pos_gate))
    neg_text_attn = block.attn.wo(
        neg_raw[:, :text_len] * F.sigmoid(neg_gate[:, :text_len])
    )

    positive = torch.cat((positive_text, image), dim=1)
    positive = positive + pregate * pos_attn
    negative_text = negative_text + pregate * neg_text_attn
    positive = positive + postgate * block.mlp(
        (1 + postscale) * block.postnorm(positive) + postshift
    )
    negative_text = negative_text + postgate * block.mlp(
        (1 + postscale) * block.postnorm(negative_text) + postshift
    )
    return positive[:, :text_len], negative_text, positive[:, text_len:]


def _nag_block_shared_image(
    block,
    positive_text,
    negative_text,
    image,
    vec,
    positive_freqs,
    negative_freqs,
    phi,
    tau,
    alpha,
    transformer_options,
):
    """Run NAG with separate text lengths and one shared image projection."""
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    pos_len = positive_text.shape[1]
    neg_len = negative_text.shape[1]
    positive = torch.cat((positive_text, image), dim=1)
    negative = torch.cat((negative_text, image), dim=1)

    pos_pre = (1 + prescale) * block.prenorm(positive) + preshift
    neg_pre = (1 + prescale) * block.prenorm(negative) + preshift
    image_pre = pos_pre[:, pos_len:]
    # EmbedND returns [B, 1, tokens, rotary_dims, 2, 2]. The token axis is
    # dimension 2; slicing dimension 1 silently produced an empty RoPE tensor.
    positive_freq_text = positive_freqs[:, :, :pos_len] if positive_freqs is not None else None
    negative_freq_text = negative_freqs[:, :, :neg_len] if negative_freqs is not None else None
    image_freqs = positive_freqs[:, :, pos_len:] if positive_freqs is not None else None

    pos_raw, pos_gate, neg_raw, neg_gate = _shared_image_attention(
        block.attn,
        pos_pre[:, :pos_len],
        neg_pre[:, :neg_len],
        image_pre,
        positive_freq_text,
        negative_freq_text,
        image_freqs,
        transformer_options,
    )
    pos_image_raw = pos_raw[:, pos_len:]
    neg_image_raw = neg_raw[:, neg_len:]
    guided_image_raw = normalized_attention_guidance(
        pos_image_raw, neg_image_raw, phi=phi, tau=tau, alpha=alpha
    )

    pos_raw = torch.cat((pos_raw[:, :pos_len], guided_image_raw), dim=1)
    pos_attn = block.attn.wo(pos_raw * F.sigmoid(pos_gate))
    neg_text_attn = block.attn.wo(
        neg_raw[:, :neg_len] * F.sigmoid(neg_gate[:, :neg_len])
    )

    positive = positive + pregate * pos_attn
    negative_text = negative_text + pregate * neg_text_attn
    positive = positive + postgate * block.mlp(
        (1 + postscale) * block.postnorm(positive) + postshift
    )
    negative_text = negative_text + postgate * block.mlp(
        (1 + postscale) * block.postnorm(negative_text) + postshift
    )
    return positive[:, :pos_len], negative_text, positive[:, pos_len:]


def _nag_edit_block(
    block,
    positive_text,
    negative_text,
    image,
    target_offset,
    vec,
    positive_freqs,
    negative_freqs,
    positive_mask,
    negative_mask,
    phi,
    tau,
    alpha,
    transformer_options,
):
    """Krea2Edit block: preserve source attention and guide target tokens only."""
    prescale, preshift, pregate, postscale, postshift, postgate = block.mod(vec)
    positive_len = positive_text.shape[1]
    negative_len = negative_text.shape[1]

    positive = torch.cat((positive_text, image), dim=1)
    negative = torch.cat((negative_text, image), dim=1)
    positive_pre = (1 + prescale) * block.prenorm(positive) + preshift
    negative_pre = (1 + prescale) * block.prenorm(negative) + preshift
    positive_raw, positive_gate = _raw_attention(
        block.attn, positive_pre, positive_freqs, transformer_options, positive_mask
    )
    negative_raw, negative_gate = _raw_attention(
        block.attn, negative_pre, negative_freqs, transformer_options, negative_mask
    )

    positive_raw = guide_attention_tail(
        positive_raw,
        negative_raw,
        positive_start=positive_len + target_offset,
        negative_start=negative_len + target_offset,
        phi=phi,
        tau=tau,
        alpha=alpha,
    )
    positive_attention = block.attn.wo(positive_raw * F.sigmoid(positive_gate))
    negative_text_attention = block.attn.wo(
        negative_raw[:, :negative_len] * F.sigmoid(negative_gate[:, :negative_len])
    )

    positive = positive + pregate * positive_attention
    negative_text = negative_text + pregate * negative_text_attention
    positive = positive + postgate * block.mlp(
        (1 + postscale) * block.postnorm(positive) + postshift
    )
    negative_text = negative_text + postgate * block.mlp(
        (1 + postscale) * block.postnorm(negative_text) + postshift
    )
    return positive[:, :positive_len], negative_text, positive[:, positive_len:]


def krea2_edit_nag_forward(
    model,
    x,
    timesteps,
    context,
    negative_context,
    source_latent,
    transformer_options,
    edit_helpers,
    phi,
    tau,
    alpha,
    ref_boost=1.0,
    ref_boost_a=1.0,
    ref_boost_mask=None,
    ref_native=False,
    pos_mode="anchor",
):
    """Krea2Edit ``[text | references | target]`` forward with target-only NAG."""
    patch = model.patch
    temporal = x.ndim == 5
    if temporal:
        batch_5d, channels_5d, frames_5d, height_5d, width_5d = x.shape
    x = edit_helpers._to_4d(x)
    batch, _, original_height, original_width = x.shape

    x = comfy.ldm.common_dit.pad_to_patch_size(
        x, (patch, patch), padding_mode="replicate"
    )
    height, width = x.shape[-2:]
    height_tokens, width_tokens = height // patch, width // patch

    source_list = source_latent if isinstance(source_latent, (list, tuple)) else [source_latent]
    sources = []
    for source_item in source_list:
        source = edit_helpers._to_4d(source_item).to(x.device, x.dtype)
        if source.shape[0] != batch:
            source = source[:1].expand(batch, *source.shape[1:])
        if not ref_native and source.shape[-2:] != (height, width):
            source = edit_helpers._fit_src(source, height, width).to(x.dtype)
        sources.append(
            comfy.ldm.common_dit.pad_to_patch_size(
                source, (patch, patch), padding_mode="replicate"
            )
        )
    source_grids = [
        (source.shape[-2] // patch, source.shape[-1] // patch) for source in sources
    ]

    positive_context = model._unpack_context(context)
    negative_context = model._unpack_context(
        _repeat_batch(negative_context, batch).to(context)
    )
    target_image = model.first(
        rearrange(
            x,
            "b c (h ph) (w pw) -> b (h w) (c ph pw)",
            ph=patch,
            pw=patch,
        )
    )
    source_images = [
        model.first(
            rearrange(
                source,
                "b c (h ph) (w pw) -> b (h w) (c ph pw)",
                ph=patch,
                pw=patch,
            )
        )
        for source in sources
    ]

    timestep = model.tmlp(
        timestep_embedding(timesteps, model.tdim).unsqueeze(1).to(target_image.dtype)
    )
    timestep_vector = model.tproj(timestep)
    positive_text = model.txtmlp(
        model.txtfusion(positive_context, mask=None, transformer_options=transformer_options)
    )
    negative_text = model.txtmlp(
        model.txtfusion(negative_context, mask=None, transformer_options=transformer_options)
    )

    positive_len = positive_text.shape[1]
    negative_len = negative_text.shape[1]
    source_lengths = [source.shape[1] for source in source_images]
    source_len = sum(source_lengths)
    target_len = target_image.shape[1]
    image = torch.cat(source_images + [target_image], dim=1)
    device = image.device

    if pos_mode == "stride1" and ref_native:
        reference_ids = [
            edit_helpers._imgids_offset(
                batch, index + 1, grid_h, grid_w, height_tokens, width_tokens, device
            )
            for index, (grid_h, grid_w) in enumerate(source_grids)
        ]
    else:
        reference_ids = [
            edit_helpers._imgids(batch, index + 1, grid_h, grid_w, device)
            for index, (grid_h, grid_w) in enumerate(source_grids)
        ]
    target_ids = edit_helpers._imgids(
        batch, 0, height_tokens, width_tokens, device
    )
    positive_ids = torch.cat(
        [torch.zeros(batch, positive_len, 3, device=device, dtype=torch.float32)]
        + reference_ids
        + [target_ids],
        dim=1,
    )
    negative_ids = torch.cat(
        [torch.zeros(batch, negative_len, 3, device=device, dtype=torch.float32)]
        + reference_ids
        + [target_ids],
        dim=1,
    )
    positive_freqs = model.pe_embedder(positive_ids)
    negative_freqs = model.pe_embedder(negative_ids)

    positive_mask = None
    negative_mask = None
    if ref_boost != 1.0 or ref_boost_a != 1.0:
        boosts = [ref_boost_a] * (len(source_images) - 1) + [ref_boost]
        positive_mask = edit_helpers._ref_attn_bias(
            boosts,
            ref_boost_mask,
            positive_len,
            source_lengths,
            target_len,
            source_grids,
            image.device,
            image.dtype,
        )
        negative_mask = edit_helpers._ref_attn_bias(
            boosts,
            ref_boost_mask,
            negative_len,
            source_lengths,
            target_len,
            source_grids,
            image.device,
            image.dtype,
        )

    transformer_options = transformer_options.copy()
    transformer_options["total_blocks"] = len(model.blocks)
    transformer_options["block_type"] = "single"
    transformer_options["reference_image_num_tokens"] = source_lengths
    transformer_options["img_slice"] = [
        positive_len + source_len,
        positive_len + source_len + target_len,
    ]
    for index, block in enumerate(model.blocks):
        transformer_options["block_index"] = index
        positive_text, negative_text, image = _nag_edit_block(
            block,
            positive_text,
            negative_text,
            image,
            source_len,
            timestep_vector,
            positive_freqs,
            negative_freqs,
            positive_mask,
            negative_mask,
            phi,
            tau,
            alpha,
            transformer_options,
        )

    combined = torch.cat((positive_text, image), dim=1)
    final = model.last(combined, timestep)
    output = final[:, positive_len + source_len:positive_len + source_len + target_len]
    output = rearrange(
        output,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=height_tokens,
        w=width_tokens,
        ph=patch,
        pw=patch,
        c=model.channels,
    )[:, :, :original_height, :original_width]
    if temporal:
        output = output.reshape(
            batch_5d, frames_5d, model.channels, original_height, original_width
        ).movedim(1, 2)
    return output


def krea2_nag_forward(
    model,
    x,
    timesteps,
    context,
    negative_context,
    transformer_options,
    phi,
    tau,
    alpha,
    text_cache=None,
):
    temporal = x.ndim == 5
    if temporal:
        batch_5d, channels_5d, frames_5d, height_5d, width_5d = x.shape
        x = x.reshape(batch_5d * frames_5d, channels_5d, height_5d, width_5d)
    elif x.ndim != 4:
        raise RuntimeError(f"Krea2 NAG expected a 4D or 5D latent, got rank {x.ndim}.")

    bs, _, h_orig, w_orig = x.shape
    patch = model.patch
    positive_context = model._unpack_context(context)
    negative_context = _repeat_batch(negative_context, bs).to(context)
    negative_context = model._unpack_context(negative_context)

    image, image_pos, h_tokens, w_tokens = model.process_img(x)
    image_tokens = image.shape[1]
    image = model.first(image)

    t = model.tmlp(timestep_embedding(timesteps, model.tdim).unsqueeze(1).to(image.dtype))
    tvec = model.tproj(t)

    cache = text_cache if isinstance(text_cache, dict) else None
    cache_allowed = cache is not None and not transformer_options.get("patches")
    positive_key = ("text", "positive", _tensor_cache_key(positive_context))
    negative_key = ("text", "negative", _tensor_cache_key(negative_context))
    positive_text = cache.get(positive_key) if cache_allowed else None
    negative_text = cache.get(negative_key) if cache_allowed else None
    if positive_text is None:
        positive_text = model.txtmlp(
            model.txtfusion(positive_context, mask=None, transformer_options=transformer_options)
        )
        if cache_allowed:
            cache[positive_key] = positive_text.detach()
    if negative_text is None:
        negative_text = model.txtmlp(
            model.txtfusion(negative_context, mask=None, transformer_options=transformer_options)
        )
        if cache_allowed:
            cache[negative_key] = negative_text.detach()

    positive_len = positive_text.shape[1]
    negative_len = negative_text.shape[1]
    device = image.device
    positive_text_pos = torch.zeros(bs, positive_len, 3, device=device, dtype=torch.float32)
    negative_text_pos = torch.zeros(bs, negative_len, 3, device=device, dtype=torch.float32)
    freqs_key = (
        "freqs",
        positive_len,
        negative_len,
        tuple(image_pos.shape),
        str(image_pos.device),
        str(image_pos.dtype),
    )
    cached_freqs = cache.get(freqs_key) if cache_allowed else None
    if cached_freqs is None:
        positive_freqs = model.pe_embedder(torch.cat((positive_text_pos, image_pos), dim=1))
        negative_freqs = model.pe_embedder(torch.cat((negative_text_pos, image_pos), dim=1))
        if cache_allowed:
            cached_freqs = (positive_freqs.detach(), negative_freqs.detach())
            cache[freqs_key] = cached_freqs
    else:
        positive_freqs, negative_freqs = cached_freqs

    use_batched = _can_batch_nag(
        positive_text, negative_text, image, positive_freqs, negative_freqs
    )
    use_shared_image = not use_batched
    execution_path = "batched" if use_batched else "shared-image"
    print(
        "[ED-CORE] Krea2 NAG execution "
        f"path={execution_path} "
        f"text_cache={'on' if cache_allowed else 'off'} "
        f"text_len={positive_len}/{negative_len} image_tokens={image.shape[1]}"
    )

    transformer_options = transformer_options.copy()
    transformer_options["total_blocks"] = len(model.blocks)
    transformer_options["block_type"] = "single"
    transformer_options["img_slice"] = [positive_len, positive_len + image.shape[1]]

    for index, block in enumerate(model.blocks):
        transformer_options["block_index"] = index
        if use_batched:
            try:
                positive_text, negative_text, image = _nag_block_batched(
                    block,
                    positive_text,
                    negative_text,
                    image,
                    tvec,
                    positive_freqs,
                    negative_freqs,
                    phi,
                    tau,
                    alpha,
                    transformer_options,
                )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                use_batched = False
                use_shared_image = True
                print(
                    "[ED-CORE] Krea2 NAG batched path ran out of memory; "
                    "falling back to shared-image path"
                )
                execution_path = "shared-image"
        if not use_batched and use_shared_image:
            try:
                positive_text, negative_text, image = _nag_block_shared_image(
                    block,
                    positive_text,
                    negative_text,
                    image,
                    tvec,
                    positive_freqs,
                    negative_freqs,
                    phi,
                    tau,
                    alpha,
                    transformer_options,
                )
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(
                    "[ED-CORE] Krea2 NAG shared-image path ran out of memory; "
                    "falling back to separate projections"
                )
                execution_path = "separate"
                use_shared_image = False
                positive_text, negative_text, image = _nag_block(
                    block,
                    positive_text,
                    negative_text,
                    image,
                    tvec,
                    positive_freqs,
                    negative_freqs,
                    phi,
                    tau,
                    alpha,
                    transformer_options,
                )

        elif not use_batched:
            positive_text, negative_text, image = _nag_block(
                block,
                positive_text,
                negative_text,
                image,
                tvec,
                positive_freqs,
                negative_freqs,
                phi,
                tau,
                alpha,
                transformer_options,
            )

    combined = torch.cat((positive_text, image), dim=1)
    final = model.last(combined, t)
    output = final[:, positive_len:positive_len + image_tokens]
    output = rearrange(
        output,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=h_tokens,
        w=w_tokens,
        ph=patch,
        pw=patch,
        c=model.channels,
    )
    output = output[:, :, :h_orig, :w_orig]
    if temporal:
        output = output.reshape(
            batch_5d, frames_5d, model.channels, h_orig, w_orig
        ).movedim(1, 2)
    return output


def krea2_nag_wrapper(executor, *args, state: Krea2NAGState, **kwargs):
    if len(args) < 3:
        raise RuntimeError("Krea2 NAG encountered an unexpected diffusion-model signature.")

    x, timesteps, context = args[:3]
    transformer_options = kwargs.get("transformer_options")
    if transformer_options is None:
        transformer_options = next(
            (value for value in reversed(args[3:]) if isinstance(value, dict)), {}
        )

    if not _nag_is_active(transformer_options, state):
        return executor(*args, **kwargs)

    cond_or_uncond = transformer_options.get("cond_or_uncond", [0])
    if any(branch != 0 for branch in cond_or_uncond):
        raise RuntimeError(
            "Krea2 NAG currently requires CFG 1.0 (positive branch only). "
            "A mixed CFG batch would violate NAG's shared-image-query requirement."
        )

    ref_latents = kwargs.get("ref_latents")
    if ref_latents is None and len(args) >= 5 and not isinstance(args[4], dict):
        ref_latents = args[4]
    if ref_latents:
        raise RuntimeError(
            "Krea2 NAG v1 does not yet support reference latents/Krea2Edit."
        )

    return krea2_nag_forward(
        executor.class_obj,
        x,
        timesteps,
        context,
        state.negative_context,
        transformer_options,
        state.phi,
        state.tau,
        state.alpha,
        state.text_cache,
    )
