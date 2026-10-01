# Krea2 Normalized Attention Guidance ED

`Krea2NormalizedAttentionGuidance 💬ED` is the ED-owned version of the Krea2
Normalized Attention Guidance node. Its attention implementation is copied
into this plugin and does not import `ComfyUI-Krea2-NAG` at runtime.

## Socket contract

| Direction | Name | Type | Meaning |
| --- | --- | --- | --- |
| input | `context` | `RGTHREE_CONTEXT` | ED context; shown first by the ED frontend. Its `model` field is used when `model` is not connected. |
| input | `model` | `MODEL` | Optional direct model path; mutually exclusive with `context`. |
| input | `nag_negative` | `CONDITIONING` | Negative conditioning used by NAG. |
| output 0 | `CONTEXT` | `RGTHREE_CONTEXT` | A copied context with the patched model in `context["model"]`. |
| output 1 | `model` | `MODEL` | Patched model for downstream model consumers. |

Recommended ED connection:

```text
Power Lora Loader ED.CONTEXT -> Krea2 NAG ED.context
Krea2 NAG ED.CONTEXT         -> Context Big ED.base_ctx
```

Alternatively, for a model-only graph:

```text
<MODEL source> -> Krea2 NAG ED.model
Krea2 NAG ED.model -> downstream MODEL input
```

`CONTEXT` and `MODEL` are mutually exclusive source sockets. Connect exactly
one: when `MODEL` is not connected, the node reads `context["model"]` and can
be placed directly after Power Loader ED's LoRA-applied CONTEXT output. The
node rejects both-connected and both-disconnected states instead of silently
choosing a source.
The frontend places `context` before `model` for a compact, readable ED node;
the Python schema keeps both model/context optional and validates that at least
one provides a model at execution time.
The node rejects a second ED NAG wrapper and validates that the source is
native Krea2 `SingleStreamDiT`. Existing workflows that only use the model
socket continue to work because the model execution path remains available and
the ED frontend repairs serialized link slot indices when it reorders sockets.

## Loading and speed

When used in CONTEXT mode, NAG receives the already LoRA-applied model from the context and creates a
ComfyUI `ModelPatcher` clone only to attach its diffusion wrapper. It does not
reload checkpoint, UNet, VAE, or LoRA files. The wrapper performs the additional
positive/negative attention work required by normalized guidance. The ED core
caches text fusion and positional encodings; when positive and negative text
lengths differ it uses `path=shared-image` to reuse the identical image Q/K/V
projection, and when lengths match it uses `path=batched`. It falls back to
`path=separate` on an out-of-memory error. Sampling remains slower than the
baseline because NAG still has two attention branches, but startup/model
loading remains a single normal pipeline.

For an 8GB GPU, the Q4 Krea2 model usually avoids the large CPU offload caused
by Q8. The optimized V5 workflow uses `Krea-2-Turbo-Q4_K_M.gguf`; restore the
Q8 filename in the UNet loader when quality is more important than speed.
