**[[中文]](README_ZH.md) | [[한국어]](README_KR.md)**

✨🍬An extension pack that adds functionality to Efficiency Nodes, enhancing the user experience. The original version can be found at: https://github.com/jags111/efficiency-nodes-comfyui 🍬

**Efficiency Nodes 💬ExtendeD (V8)**
=======

　

## Workflow Examples:

- ##### Main Workflow

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Main.png" alt=""></div>
      <div class="txt-wrap"><p>(EXIF included)</p></div>
  </div>

- ##### Regional Workflow

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Regional.png" alt=""></div>
      <div class="txt-wrap"><p>(EXIF included)</p></div>
  </div>

- ##### Flux Workflow

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Flux.png" alt=""></div>
      <div class="txt-wrap"><p>(EXIF included)</p></div>
  </div>

- ##### Qwen Workflow

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Qwen.png" alt=""></div>
      <div class="txt-wrap"><p>(EXIF included)</p></div>
  </div>

- ##### LoRA Normalizer / Random Selector + XY Sweep / XY Plot Demo Workflows (JSON)

  Three compact, ready-to-load example workflows are bundled in [`workflows/`](workflows/). They use **only ComfyUI core nodes + `efficiency-nodes-ED`** (no other custom-node packs are required) and a small 6-row MOSS LoRA stack as a sample.

  | Demo | Workflow file | What it demonstrates |
  |---|---|---|
  | Single X-axis sweep | [`ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json`](workflows/ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json) | `XY Input: LoRA Sweep 💬ED` with `batch_count=4`, `axis=X Model`, `apply_normalizer=true`; only `XY Plot.X` is connected (`Y` left empty). Excluded `figz_style` (row multiplier `0.50`) is swept `0.2→0.8` → cell finals **0.10 / 0.20 / 0.30 / 0.40**. `min_strength_map=0.05` maps included `0.40→0.10` and `0.20→0.05`; `4step` stays `1.00`. |
  | XY n×n grid | [`ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json`](workflows/ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json) | Two Sweep nodes (`X Model` and `Y Model`, each `batch_count=3`, `apply_normalizer=true`) feed `XY Plot.X/Y` → **3×3** grid. `target_weight=2.00` rescales included rows per cell; excluded `4step=1.00` and `figz_style = 0.80 × 0.50 = 0.40` stay outside the sum. `rounding_normalize` / `rounding_exclude` are both 2 decimals. |
  | Linear Normalizer → Random Selector | [`ED_LoRA_Random_Selector_Demo.json`](workflows/ED_LoRA_Random_Selector_Demo.json) | `Power Lora Loader ED.LORA_PIPE → LoRA Weight Normalizer → LoRA Random Selector → Context Big → KSampler`: Normalizer emits `LORA_PIPE` (normalized strengths + lock metadata); Selector reads that pipe, randomizes 2 of the 5 Normalize LoRAs (`use_normalizer_excludes=true`, `lora_count=2`, `Model1=0.2~0.8`, `Model2=0.3~0.7`, 2 decimals, `random_seed=0`), keeps `4step` locked at `1.0`, and preserves the other 3 rows at normalized strengths (`1.2 / 0.6 / 0.3`). Outputs `SEED` (STRING) and `SELECTED` (STRING). |

  **How to load:** drag a JSON file onto the ComfyUI canvas or copy it into `ComfyUI/user/default/workflows/`, press `Ctrl+F5`, open it from the Workflows list, then Queue. Each run saves both the individual cells and a labeled `XY_PLOT_IMAGE` grid (`XY Plot` → `ksampler_output_image = Plot+Image`).

  **Mapping rules shown by the demos** (same rules apply to your own stack):

  - `LoRA Weight Normalizer ED` reads the enabled stack automatically from `Power Lora Loader ED.LORA_PIPE`; no LoRA names or strengths need to be typed again.
  - **Excluded row** final strength = `Power Loader strength × exclude_lora_N_strength`. The multiplier sits on the right side of each exclude bar (default `1.00`, range `0–10`, arrow steps `0.05`; `0` skips that LoRA). Excluded rows do **not** enter the normalization sum.
  - **`min_strength_map > 0`** (normalize mode, highlighted yellow): the smallest included original strength maps to `min_strength_map`, and the other included rows scale proportionally: `applied = min_strength_map × source / min_source` (e.g. `0.20→0.05`, `0.40→0.10`). It has priority over `target_weight`, so `target_weight` is ignored for scaling; excluded rows and `blend` ratios are unaffected.
  - **`min_strength_map = 0`** (off): included rows scale as `applied = source × target_weight / included_total`.
  - `rounding_normalize` and `rounding_exclude` independently round applied strengths half-up to 1 or 2 decimals. With rounding active, the applied total floats around `target_weight` (e.g. `0.128→0.13`, `0.256→0.26`).
  - `apply_normalizer=false` on Sweep/Plot keeps the original ED behavior (only sweep target strengths are overridden; the Normalizer is bypassed inside XY cells). `true` turns the switch bar yellow and applies the active Normalizer settings to every cell.
  - The Normalizer `INFO` output (shown through core `PreviewAny`) reports counts, mapping factor, rounding and the static Power Loader stack summary. Per-cell XY mapping is printed in the console as `[XY-ED-NORM] ... effective stack` and appears in the grid labels.

  **Model files used by the bundled examples** (example filenames — replace them with local equivalents if needed):

  - `models/unet/moss_base_turbo_v1.1_int8_convrot.safetensors`
  - `models/text_encoders/moss_sft_txt_qwen3.5_9b_int8_convrot.safetensors` (`CLIPLoader`: type `moss_image`, device `cpu`)
  - `models/vae/flux2-vae.safetensors`
  - Six example rows under `models/loras/Moss/`: `moss_sft_4step_chk60000_rank_64_lora_comfyui`, `figz_style-Moss`, `cinevivid_mossV1`, `cinematic_fantasy_moss_v3`, `realistic_v1`, `3dcharacter-moss`.

  **Plugins and nodes used by the demo workflows:**

  | Plugin | GitHub | Nodes used in the demos |
  |---|---|---|
  | ComfyUI (core) | https://github.com/comfyanonymous/ComfyUI | `UNETLoader`, `CLIPLoader`, `VAELoader`, `CLIPTextEncode`, `ConditioningZeroOut`, `EmptyFlux2LatentImage`, `PreviewAny` |
  | efficiency-nodes-ED (this pack) | https://github.com/NyaamZ/efficiency-nodes-ED | `Power Lora Loader 💬ED (LORA_STACK)`, `LoRA Weight Normalizer 💬ED`, `Context Big 💬ED`, `XY Input: LoRA Sweep 💬ED`, `XY Plot`, `KSampler (Efficient) 💬ED` |

  No other third-party custom nodes are needed to open or run these two JSON workflows.

  **Related nodes, references & credits (optional — not required by the demos):**

  | Project / node | GitHub | Relation |
  |---|---|---|
  | Efficiency Nodes (original) | https://github.com/jags111/efficiency-nodes-comfyui | Original Efficiency Nodes project (Efficient Loader / KSampler Efficient / XY Plot concepts) that this ED pack extends. |
  | StarNodes — Star Dynamic LoRA Weight (`StarLoraWeightNormalizer`) | https://github.com/Starnodes2024/ComfyUI_StarNodes | Reference semantics for `LoRA Weight Normalizer ED` normalize/blend weighting. The ED node reads the stack automatically, adds per-row exclude toggles + strength multipliers, `min_strength_map`, split rounding and `INFO`. |
  | ComfyUI-LoRA-Optimizer — LoRA AutoTuner / LoRA Optimizer / Merge Selector | https://github.com/ethanfel/ComfyUI-LoRA-Optimizer | Related LoRA stack optimizer / auto-tuner; optional and **not** used by these demos. Its adapter validation may reject MOSS LoRAs containing extra `*.norm.w_norm` tensors. |
  | rgthree-comfy | https://github.com/rgthree/rgthree-comfy | Source of the `RGTHREE_CONTEXT` socket lineage and optional context utilities; the ED `Context Big 💬ED` node in these demos is provided by this pack. |
  | ComfyUI-Custom-Scripts | https://github.com/pythongosssss/ComfyUI-Custom-Scripts | Optional `ShowText` (`pysssss`) text preview; the demos use core `PreviewAny` for the Normalizer `INFO` output instead. |

  Further documentation: [`LORA_WEIGHT_NORMALIZER_ED.md`](LORA_WEIGHT_NORMALIZER_ED.md), [`LORA_RANDOM_SELECTOR_ED.md`](LORA_RANDOM_SELECTOR_ED.md), [`XY_LORA_SWEEP_ED.md`](XY_LORA_SWEEP_ED.md), [`XY_LORA_PLOT_ED.md`](XY_LORA_PLOT_ED.md), [`POWER_LORA_LOADER_ED.md`](POWER_LORA_LOADER_ED.md).



　

## **Basic Overview:**



- ## Context:

  Unlike the original Efficiency Nodes, 💬ED Nodes exchange the <code>context</code> link.

  Think of the `context` link as a bundle combining multiple links like `model`, `clip`, `vae`, `conditioning`, etc.

  

  - When creating workflows, you might end up with spaghetti-like connections like this: 

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0001.jpg" width="600" style="display: inline-block;">
    </p>

  - Using the `context` link simplifies it:

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0002.png" width="600" style="display: inline-block;">
    </p>

  - It’s not limited to 💬ED Nodes - other nodes can use it too.

    <div id="wrap">
        <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0003.png" alt=""></div>
        <div class="txt-wrap"><p>(EXIF included)</p></div>
    </div>

  - The `context` link output by Efficient Loader 💬ED includes the following:

    <div id="table">
        <table style="text-align: center;">
                <tbody>
                    <tr>
                        <td rowspan="17" style="width:60%"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0005.png" width="1200" style="display: inline-block;"></td>
                        <th style="background-color:palegreen;">context</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:MediumPurple;">model</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:Gold;">clip</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:HotPink;">vae</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:LightPink;">positive</th>
                        <td>conditioning</td>
                    </tr>
                    <tr>
                        <th style="background-color:LightPink;">negative</th>
                        <td>conditioning</td>
                    </tr>
                    <tr>
                        <th style="background-color:Plum;">latent</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:LightSkyBlue;">image</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">seed</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">step_refiner</th>
                        <td>Instead contains batch_size</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">cfg</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">ckpt_name</th>
                        <td></td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">clip_width</th>
                        <td>image width</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">clip_height</th>
                        <td>image height</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">text_pos_g</th>
                        <td>positive prompt</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">text_neg_g</th>
                        <td>negative prompt</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">mask</th>
                        <td></td>
                    </tr>
                </tbody>
            </table>
    </div>

　

- ## Checkpoint, LoRA, and Embedding Thumbnails:

  Efficient Loader 💬ED, LoRA Stacker 💬ED, and Embedding Stacker 💬ED display thumbnails when selecting models.

   

  - Thumbnail Style

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0006.png" alt="" width="600" style="display: inline-block;"></p>

  - Tree Style

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0007.png" alt="" width="600" style="display: inline-block;"></p>

  - In settings > Appearance > Thumbnails > 💬ED Thumbnails display mode, you can choose the style

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0008.png" width="600" style="display: inline-block;">
    </p>

  - Thumbnails may not appear initially. To enable them:

    Click ℹ️ in the widget of the Efficient Loader 💬ED or LoRA Stacker 💬ED node.
     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0046.png" width="500" style="display: inline-block;"></p>

    after <code>fetch info from civitai</code> click,

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0017.png" width="500" style="display: inline-block;"></p>

    Click the <code>Use as preview</code> button at the bottom to save it. (You can also directly specify the MODEL FILENAME with .jpg or .png)

     <p></p>
	 
  - If settings > pyssss > ModelInfo > Model Info - Image Preview Max NSFW Level is set to PG or PG13, it is considered that pyssss’ Model Info is not used. When <code>fetch info from civitai</code> is clicked, the SHA and TXT files will be deleted.
    

　


- ## Wildcards:

  Efficiency Nodes 💬ED supports wildcards.

   

  - ### Usage

    - Use `Select to add wildcard` in Get booru Tag 💬ED to easily add wildcards.

      <p align="left">
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0009.png" width="400" style="display: inline-block;">
      </p>

    - Wildcards are shared with Impact Pack’s wildcards: `ComfyUI\custom_nodes\comfyui-impact-pack\wildcards`
    - All common wildcard syntax can be used. LoRA is also supported, but nested wildcards inside a wildcard are not allowed.
    - LoRA can be used in the following formats: `<lora:File>`, `<lora:File:0.7>`, or `<lora:File:0.2:0.4>`.
    - The LoRA ‘File’ name can be found in the LoRA information screen under File.
    - Wildcard encoding is handled by Efficient Loader 💬ED, so Get booru Tag 💬ED is not strictly required.
    - Supports comments: `#`, `//`, `/* */`.

    

  - ### Sequential Wildcards

    - In Get booru Tag 💬ED, write `__wildcard__#ASC0` in the `text_b` field.

      <p align="left">
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0010.png" width="400" style="display: inline-block;">
      </p>

    - `#ASCXX` iterates upward from the specified number (stops at max).

    - `#DSCXX` iterates downward from the specified number (stops at 0).
      (If unsure of the max, use `#DSC1000` as a rough estimate.)

    - `#FIXXX` fixes the value

    - Sequential wildcards are only available via Get booru Tag 💬ED.
    

　

- ## Regional Prompt:

  Regional prompts allow different prompts for specific areas. ([Regional Workflow](https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_regional.png))

  Requires installation of [**A8R8 ComfyUI Nodes**](https://github.com/ramyma/A8R8_ComfyUI_nodes).

  

  - ### Regional Prompt - Text 2 Image

    1. Right-click Regional Stacker 💬ED, input aspect ratio, and click `Create empty image`. This auto-fills dimensions in Efficient Loader 💬ED and loads an empty image into `Load Image` connected to Regional Script 💬ED.

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0011.png" width="300" style="display: inline-block;">
       </p>

    2. Define regions with masks and write prompts. (Attach LoRA Stacker 💬ED if needed.)

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0012.jpg" width="800" style="display: inline-block;">
       </p>

    3. Write a base prompt and execute the queue.

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0013.png" width="700" style="display: inline-block;">
       </p>

    4. Result:

       <div id="wrap">
           <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0014.png" alt="" width="400" style="display: inline-block;"></div>
           <div class="txt-wrap"><p>(EXIF included)</p></div>
       </div>
        
       

  - ### Regional Prompt - Image 2 Image

    1. If [ComfyUI-ImageGallery-ED](https://github.com/NyaamZ/ComfyUI-ImageGallery-ED) is installed, double-clicking an image opens the gallery.

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0015.png" width="600" style="display: inline-block;">
       </p>

    2. Click the red section to load the current image into `Load Image` connected to Regional Script 💬ED.

    3. Define masks, write prompts, and queue.
    

　

- ## ControlNet:

  Attach `Control Net Stacker` to Efficient Loader 💬ED to use ControlNet.

  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0016.png" width="800" style="display: inline-block;">
  </p>

  ControlNet and Regional Script can be used simultaneously.

　

- ## Get booru Tag:

  1. If you find a good image on Danbooru or Gelbooru, copy its URL:

     <p align="left">
       <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0018.jpg" width="600" style="display: inline-block;">
     </p>

  2. Paste it into the `url` field of `Get booru Tag 💬ED`:

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0019.png" width="500" style="display: inline-block;"></p>

  3. Tags are extracted in real-time (comments are marked with `/* */`):

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0020.png" width="500" style="display: inline-block;"></p>
     Supported booru site:
  
     - [danbooru](https://danbooru.donmai.us)
  
     - [gelbooru](https://gelbooru.com)
  
     - [aibooru](https://aibooru.online)
  
     - [safebooru](https://safebooru.org)
  
     - [xbooru](https://xbooru.com)
  
     - [yande.re](https://yande.re)
	   
       
  
  
  4. When there are too many tags and it feels overwhelming, you can use the <code>Group tags by category</code> widget in the Get booru Tag 💬ED node.

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0042.png" width="500" style="display: inline-block;"></p>

  5. Clicking it will group the tags by category.

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0043.png" width="500" style="display: inline-block;"></p>

  6. The inputs `text_a` and `text_c` are simply combined and output as `text`.

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0044.png" width="500" style="display: inline-block;"></p>

　

- ## Set_seed_cfg_sampler:

  Nodes like `KSampler (Efficient) 💬ED`, `FaceDetailer 💬ED`, and `Ultimate SD Upscale 💬ED` include the `set_seed_cfg_sampler` widget.

  Configure `seed`, `cfg`, `sampler`, and `scheduler` once in `Efficient Loader 💬ED` - no need to set them repeatedly.

  - `from context`: Uses settings from `context` output by `Efficient Loader 💬ED`.
  - `from node to ctx`: Exports current node settings to `context`.
  - `from node only`: Uses current node settings without saving to `context`.

  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0023.png" width="400" style="display: inline-block;">
  </p>

　

- ## XY Plot:

  XY plots help find optimal settings (e.g., for `cfg` or `sampler`).

  1. Right-click `KSampler (Efficient) 💬ED` > `Add script` > `XY plot`.

     <p align="left">
       <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0024.png" width="500" style="display: inline-block;">
     </p>
  
  2. Set `ksampler_output_image` to `Plot`.

     Right-click `XY plot` > `Add X input` > `XY Input: Sampler/Scheduler`

     Right-click `XY plot` > `Add Y input` > `XY Input: Sampler/Scheduler`

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0025.png" width="500" style="display: inline-block;"></p>

  3. Running the queue displays optimal settings at a glance:

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0026.jpg" width="700" style="display: inline-block;"></p>

　

- ## Refiner script:

  Adapted from `KSampler (Advanced)`.

  

  - ### Uses Cases

    1. Hires FIx

       - Faster and less distortion compared to `Ultimate SD Upscale 💬ED`.
       
    2. Refining with Different Models:
       - Adjust colors, textures, etc.
    
    
    
  - ### Hires Fix with Refiner Script
  
    1. Upscale 2x using `Load Image 💬ED` (with `upscale_method` and `keep_proportions`).
  
       (Setting <code>keep_proportions</code> to 2x automatically adjusts the <code>width</code> and <code>height</code> without needing to input them manually.)
  
       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0035.png" width="400" style="display: inline-block;">
       </p>
  
    2. Right-click `KSampler (Efficient) 💬ED` > `Add script` > `Refiner Script 💬ED`.
  
       Set `steps`, `denoise`, and `start_at_step`.
  
       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0036.png" width="600" style="display: inline-block;">
       </p>

    3. You can attach the LoRA Stacker 💬ED to the Refiner Script 💬ED.

       (This is an additional LoRA used during refining. If a different model is loaded, only this LoRA will be used. For example, if the character becomes distorted or the proportions look off after Hires Fix, using a LoRA like [this one](https://civitai.com/models/1461427) can help improve the result.)

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0045.png" width="600" style="display: inline-block;">
       </p>

    4. Run the queue.
  
       <div id="wrap">
           <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0037.png" alt="" width="400" style="display: inline-block;"></div>
           <div class="txt-wrap"><p>(EXIF included)</p></div>
       </div>

　



- ## 💬ED Node Descriptions:

  <details>
      <summary><b>Efficient Loader 💬ED</b></summary>
  <ul>
          <p></p>
      <li>Combines Load Checkpoint, CLIP Set Last Layer, Empty Latent Image, and Repeat Latent Batch into one node with enhanced functionality.<br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0021.png" width="250" style="display: inline-block;">
        </li>
      <p></p>
      <li>Switch between <code>Txt2Img</code>, <code>Img2Img</code>, and <code>Inpaint</code> with one click.<br><i>(<code>Txt2Img</code> mode auto-sets denoise=1 in connected KSampler (Efficient) 💬ED.)</i><br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0047.png" width="250" style="display: inline-block;">
        </li>
      <p></p>
      <li><code>Inpaint(MaskDetailer)</code> mode:  Uses Impact Pack’s MaskDetailer for better quality (avoids degradation)<br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0048.png" width="250" style="display: inline-block;">
        </li>
      <li>Saves seed, cfg, sampler, and scheduler to <code>context</code> for reuse in other nodes.</li>
      <li>Click ℹ️ on the checkpoint to view the model information. (Run <code>fetch info from civitai</code> first.)
        <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0053.png" width="250" style="display: inline-block;"><br>
          <i>(When running <code>fetch info from civitai</code>, large models may load slowly the first time while searching for the hash value. It is recommended to click "<code>Use as preview</code>" once during the initial run.)</i><br></p>
      </li>																																													 
      <p></p>
      <li>Right-click menu:<br>
          <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0049.png" width="150" style="display: inline-block;">
          <p> <code>📐 Aspect Ratio...</code> Auto-fills <code>image_width</code>/<code>image_height</code> with preset ratios (◆ = recommended).<br>
            <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/f92fdd33-ddcb-4b42-904c-4c67a52e4aa0" width="250" style="display: inline-block;"><br></p>
      </li>
      <p></p>
      <li>Tiled VAE Encoding<br>
          <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/b160f24f-09f6-460f-a1a4-e906077ff61b" width="300" style="display: inline-block;"><br>
            - In the Property Panel, setting <code>Use tiled VAE encode</code> to true enables the use of Tiled VAE<br>
      </li>
      <p></p>
      <li>Supports <code>lora_stack</code> and <code>cnet_stack</code> connections.</li>
      <p></p>
      <li>In the Property Panel, you can configure the prompt <a href="https://github.com/BlenderNeko/ComfyUI_ADV_CLIP_emb">encoding method</a> using <code>Token normalization</code> and <code>Weight interpretation</code>.</li>
      <p></p>
      <li><code>Use Latent Rebatch</code> (default: true) splits batch processing for stability.</li>
      <p></p>
      <li><code>Clip skip=0</code> disables CLIP skip.</li>
      <p></p>
  </ul>
  </details>
  <details>
      <summary><b>KSampler (Efficient) 💬ED</b></summary>
  <p></p>
  <ul>
  - Modified to accept <code>context</code> input. Outputs sampled images to <code>CONTEXT</code> and <code>OUTPUT_IMAGE</code>; <code>steps</code> to <code>STEPS_INT</code>.<p></p>
  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0022.png" width="500">
  </p>
      <p></p>   
      <p></p>
      <li>Tiled VAE Decode<br>
        - Enable <code>Use tiled VAE decode</code> in Properties Panel for large images<br>
      </li>
  </ul>
  </details>
  <details>
      <summary><b>Inpaint(MaskDetailer) Mode</b></summary>
  <ul>
  <p></p>
  - When you select Inpaint (MaskDetailer) mode in Efficient Loader 💬ED, the Efficient Sampler 💬ED switches to Mask Detailer mode.<p></p>
  - Integrates Impact Pack’s MaskDetailer for good quality.<p></p>
  <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/09e4dfd2-e1f7-4118-8bb2-2adcdca236d0" width="400">
  </p>
  - Can configure <code>drop size, cycle, inpaint model, noise mask feather</code> in Properties Panel.<p></p>
  </ul>
  </details>
  <details>
      <summary><b>Load Image 💬ED</b></summary>
  <ul>
  <p></p>
  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0026.png" width="400">
  </p>
  - Combines image loading and upscaling. Extracts prompt text from metadata.<p></p>
  <li>Upscale: Select method in <code>upscale_method</code>, input <code>width</code>/<code>height</code>.<br>
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0027.png" width="400"><br>
  </li>
  <li>You can upscale an image while preserving its aspect ratio using <code>keep_proportions</code>.</li>
  <li>Values like 1.5x, 2x, or 3x ignore the <code>width</code> and <code>height</code> settings and automatically adjust the dimensions according to the aspect ratio.</li>
  <li><code>based on width</code> keeps the specified <code>width</code> and automatically adjusts the height according to the aspect ratio.</li>
  <p></p>
  - When the queue runs, the prompt and seed are displayed as shown below.<br>
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/5b18adb0-5e8e-4cc0-963d-287cb5d19e38" width="700"><br>
   </ul>	   
  </details>
  <details>
      <summary><b>Save Image 🔔ED</b></summary>
  <ul>
  <p></p>
  <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/8e730793-1c61-4152-90a7-343de68d16a6" width="300">
  </p>
  - Modified Save Image node with <code>context</code> input and audible notification.<p></p>
  <li>Toggle sound in Properties Panel (Play sound, Sound Volume 0–1; <b>Play sound is off by default</b>; the title shows <code>🔕ED</code> when off and <code>🔔ED</code> when on; older saved workflows migrate the legacy default-on value to off on first load, and a later manual enable is kept).<br>
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/946fcc7f-6a06-4377-bfde-4516d616bd55" width="500"><br>
  </li>
  <p></p>
  <li>To change the notification sound, replace the file at <code>efficiency-nodes-comfyui\js\assets\notify.mp3</code>.</li>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Stacker 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0051.png" width="300">
    </p>
    - Loads up to 9 LoRAs simultaneously.<p></p>
    <p></p>
    <li>Folder-based submenus with previews <br>
      <img src="https://github.com/user-attachments/assets/2e98c870-1d8f-407d-83da-953c6ab13e87" width="300"><br>
    </li>
    <p></p>
    <li>Click the toggle button to turn individual LoRAs on or off.<br>
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0054.png" width="300"><br>
    </li>
    <p></p>
    <li>Click ℹ️ in the LoRA widget to conveniently find trigger words (Trained Words) as shown below.<br>	
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0050.png" width="400">
    </li>
  </ul>
  </details>
  <details>
    <summary><b>Embedding Stacker 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/66ca8ba4-f6e9-4881-ba8f-e737d8609515" width="400">
    </p>
    - As a simple feature, Efficient Loader 💬ED appends embedding strings to the end of both positive and negative prompts.<br><br>
    <p></p>
    <li>Works only with Efficient Loader 💬ED.</li>
    <p></p>
    <li>Just like the LoRA Stacker, click ℹ️ in the selection window to view information.</li>
    <p></p>
  </ul>
  </details>
  <details>
    <summary><b>Wildcard Encode 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0028.png" width="400">
    </p>
    - The node that handles wildcards when Efficient Loader 💬ED's <code>Use Latent Rebatch</code> is set to true.<br>
    <i>(It was created to apply wildcards separately for each batch.)</i><br>
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0029.png" width="600">
    <p></p>
    <li>It looks similar to the Context node and performs the same function.</li>
    <p></p>
    <li>If you set <code>Turn on Apply Lora</code> to true in the Properties Panel, you can delay the timing of Lora application.<br>
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0030.png" width="400">
    </li>
    <p></p>
  </ul>
  </details>
  <details>
    <summary><b>TIPO Script 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0032.png" width="250">
    </p>
    - A modified version of the TIPO node that can accept <code>context</code> as an input.<p></p>
    - This is a node that randomly creates prompts. For more details, refer to <a href="https://github.com/KohakuBlueleaf/z-tipo-extension">this link</a>.<p></p>
    - To use this, you need to install z-tipo-extension.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Regional Stacker 💬ED, Regional Script 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0038.png" width="500">
    </p>
    - Nodes used for regional prompts.<p></p>
    - The <code>url</code> in Regional Script 💬ED functions the same as the <code>url</code> in Get booru Tag 💬ED. It can get tags from Gelbooru or Danbooru.<p></p>
    - Regional Script 💬ED supports wildcard input.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Refiner Script 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0039.png" width="300">
    </p>
    - A node that adds a refining process to the KSampler (Efficient) 💬ED node.<p></p>
    - By attaching a Load Checkpoint node, you can perform refining with a different model as shown below.<br><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0040.png" width="500"><p></p>
    - Setting <code>ignore_batch_size</code> to true means the operation runs only once, ignoring <code>ibatch_size</code>.<p></p>
    - <code>do_refine_only</code> set to true means only refining is done; set to false means the image is sampled first, then refined.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Int Holder 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0033.png" width="400">
    </p>
    - A node that remembers the <code>steps</code> used when generating an image with KSampler (Efficient) 💬ED and stores it in <code>context</code> when running Hires Fix.<p></p>
    - If <code>steps</code> exists in <code>context</code>, FaceDetailer 💬ED and Ultimate SD Upscale 💬ED will prioritize using it.<p></p>
    - A node created to avoid the hassle of entering <code>steps</code> manually each time.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>FaceDetailer 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/3c79367f-e2f7-4f3c-bffe-48be9a6627c9" width="250">
    </p>
    - FaceDetailer addon from Impact pack.<p></p>
    - A modified version that can accept <code>context</code> as input.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>MaskDetailer 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/87bbd155-8b06-423d-b8e8-04a8f55b223d" width="250">
    </p>
    - MaskDetailer addon from Impact pack.<p></p>
    - A modified version that can accept <code>context</code> as input.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Detailer (SEGS) 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/c538b972-0e14-4b53-861d-ed0f78da0248" width="250">
    </p>
    - Detailer (SEGS) addon from Impact pack.<p></p>
    - A modified version that can accept <code>context</code> as input.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Ultimate SD Upscale 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/34fc20e4-8577-4716-9197-f63a31a6a31f" width="200">
    </p>
    - Ultimate SD Upscale addon.<p></p>
    - A modified version that can accept <code>context</code> as input.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Power Lora Loader 💬ED (LORA_STACK)</b></summary>
  <ul>
    <p></p>
    - Expanded LoRA stack loader with enable toggles, separate Model / CLIP strengths and previews. Outputs <code>CONTEXT</code>, <code>LORA_PIPE</code>, <code>MODEL</code>, <code>CLIP</code> and <code>LORA_STACK</code>; downstream ED XY and Normalizer nodes read the immutable stack from <code>LORA_PIPE</code>.<p></p>
    - See <a href="POWER_LORA_LOADER_ED.md">POWER_LORA_LOADER_ED.md</a>.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Weight Normalizer 💬ED</b></summary>
  <ul>
    <p></p>
    - Automatically reads the enabled LoRA stack from <code>Power Lora Loader ED.LORA_PIPE</code> and outputs a remapped <code>MODEL</code>, a detailed <code>INFO</code> text report, and a <code>LORA_PIPE</code> carrying the final effective strengths plus lock metadata (feeds the linear <code>LoRA Random Selector 💬ED</code> chain or <code>Context Big.lora_pipe</code>). It replicates the Star LoRA Weight Normalizer's <code>normalize</code> / <code>blend</code> behavior without duplicating LoRA rows.<p></p>
    - Parameters: <code>mode</code> (<code>normalize</code> / <code>blend</code>), <code>min_strength_map</code> (0 = off; &gt;0 maps the smallest included strength to that value proportionally and takes priority over <code>target_weight</code>; yellow bar), <code>target_weight</code>, <code>rounding_normalize</code> and <code>rounding_exclude</code> (off / 1 decimal / 2 decimals, independent), and <code>exclude_count</code> with dynamic exclude rows (<code>exclude_lora_N</code> toggle bar + <code>exclude_lora_N_strength</code> multiplier, default <code>1.00</code>).<p></p>
    - Excluded rows stay outside the normalization sum and are applied at <code>Power Loader strength × row multiplier</code> (e.g. <code>0.80 × 0.50 = 0.40</code>). <code>LORA_PIPE</code> carries every row at its final strength in normalize mode (included rows normalized/mapped/rounded; excluded rows multiplied), and only the fixed excluded rows in blend mode, plus <code>ed_locks</code> so a downstream selector never randomizes excluded rows or re-applies multipliers. In XY Sweep/Plot, the <code>apply_normalizer</code> switch applies these rules to every cell when enabled.<p></p>
    - See <a href="LORA_WEIGHT_NORMALIZER_ED.md">LORA_WEIGHT_NORMALIZER_ED.md</a> and the bundled <a href="workflows/ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json">single-X</a> / <a href="workflows/ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json">n×n grid</a> demo JSONs.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Random Selector 💬ED</b></summary>
  <ul>
    <p></p>
    - Recommended linear wiring: <code>Power Lora Loader ED → LoRA Weight Normalizer ED → LoRA Random Selector ED</code> (or directly <code>Power Lora Loader ED.LORA_PIPE → Selector.lora_pipe</code>). Reads the upstream <code>ED_LORA_PIPE</code>, randomly selects <code>lora_count</code> rows and overrides strengths inside <code>Model{i}S~Model{i}E</code> (integer / 1 / 2 / 3 decimals). Honors upstream Normalizer <code>ed_locks</code>: with <code>use_normalizer_excludes=true</code> excluded rows stay out of candidates and fixed at Normalizer-applied strengths; other rows keep pipe baseline. <code>apply_normalizer</code> (default <code>false</code>, <b>yellow bar when true</b>) has the same meaning as on <code>XY Input: LoRA Sweep / Plot</code>: when true it rebuilds the stack from the Normalizer lock's pre-normalization <code>source_strengths</code> (unselected rows = source strengths, selected rows = random strengths, excluded rows = locked applied strengths) and maps it once through the workflow Normalizer (<code>min_strength_map</code> / <code>target_weight</code> / rounding; locked excluded rows are not multiplied twice), so random strengths are really mapped on a linear chain (e.g. source 0.2–1.0 with <code>min_strength_map=0.05</code> maps a random 1.0 → 0.25); <code>Power Loader → Selector</code> can normalize on its own too. <code>remove_unselected_loras</code> deletes unselected non-excluded rows when true.<p></p>
    - Outputs: <code>MODEL</code>, <code>LORA_PIPE</code> (final effective stack + propagated locks), <code>INFO</code>, <code>SEED</code> (actual seed used, STRING), <code>SELECTED</code> (selected LoRAs as <code>name: strength</code>; final applied strength when <code>apply_normalizer=true</code> in normalize mode); not a <code>SCRIPT</code>. <code>random_seed=0</code> re-rolls each run; legacy graphs (Selector → Normalizer / parallel) still fall back to prompt detection.<p></p>
    - Image metadata: wire <code>SEED</code> / <code>SELECTED</code> / <code>LORA_PIPE</code> / <code>INFO</code> into <code>Save Image 🔔ED</code>; read back with <code>Load Image with LoRA Info 💬ED</code> or <code>Load Image 💬ED</code>. See <a href="LORA_RANDOM_SELECTOR_ED.md">LORA_RANDOM_SELECTOR_ED.md</a> and <a href="IMAGE_LORA_METADATA_ED.md">IMAGE_LORA_METADATA_ED.md</a>.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Load Image with LoRA Info 💬ED / Save Image 🔔ED metadata</b></summary>
  <ul>
    <p></p>
    - <code>Load Image with LoRA Info 💬ED</code> is a standalone open/upload-image node with only the <code>image</code> input. Outputs: <code>IMAGE</code>, <code>MASK</code>, <code>INFO</code>, <code>SEED</code> (INT), <code>SELECTED_LORAS</code>, <code>ALL_LORAS</code>. It reads ED chunks (<code>ed_seed</code> / <code>ed_selected_loras</code> / <code>ed_all_loras</code> / <code>ed_lora_info</code>) first, then falls back to A1111 <code>parameters</code> (Seed, <code>&lt;lora:...&gt;</code>), Selector INFO <code>Selected (...)</code>, and the embedded API prompt's relevant Power Loader / LoraLoader rows (source strengths only). <code>Load Image 💬ED</code> also gains the same <code>SEED</code> / <code>SELECTED_LORAS</code> / <code>ALL_LORAS</code> / <code>INFO</code> outputs after its original three.<p></p>
    - <code>Save Image 🔔ED</code>: <code>output_folder</code> and <code>filename_prefix</code> are separated (legacy slashes in <code>filename_prefix</code> with empty folder auto-split; <code>%date:...%</code> tokens supported). It also outputs <code>IMAGE</code>, passing the saved image batch unchanged to downstream nodes (preview / post-process / second save). Optional metadata inputs: <code>used_seed</code>, <code>lora_pipe</code>, <code>selected_loras</code>, <code>info</code>, plus optional overrides <code>positive_prompt</code> / <code>negative_prompt</code> / <code>model_name</code>.<p></p>
    - Civitai auto-detection: the save node extracts prompts, Steps, CFG, sampler/scheduler, Seed, model and LoRA rows from the execution prompt graph and writes A1111 <code>parameters</code> with <code>Model hash</code>, <code>Lora hashes</code> and <code>Hashes</code> (AutoV2 = first 12 hex of SHA-256, cached in <code>.ed_civitai_hash_cache.json</code>). Uploading the PNG to Civitai Gallery → Add Post auto-fills prompt, settings and LoRA/model links without manual LoRA lists. See <a href="IMAGE_LORA_METADATA_ED.md">IMAGE_LORA_METADATA_ED.md</a>.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>XY Input: LoRA Sweep 💬ED / XY Input: LoRA Plot</b></summary>
  <ul>
    <p></p>
    - <code>XY Input: LoRA Sweep 💬ED</code>: immutable-stack LoRA sweep sourced from <code>Power Lora Loader ED.LORA_PIPE</code>. Supports <code>batch_count</code> (number of cells), <code>axis</code> (<code>X Model</code>, <code>X Clip</code>, <code>Y Model</code>, <code>Y Clip</code>, <code>X Model and Clip</code>, <code>Y Model and Clip</code>), dynamic scan rows with Model/Clip Start–End ranges, and the <code>apply_normalizer</code> boolean switch (default <code>false</code>; true highlights yellow and applies the Normalizer mapping per cell).<p></p>
    - <code>XY Input: LoRA Plot</code>: legacy post-stack overlay composer with the same <code>apply_normalizer</code> switch; when enabled it also rebuilds cells from the raw base model + full stack and runs the Normalizer mapping instead of layering a second copy onto the already-applied model.<p></p>
    - Connect one Sweep node to <code>XY Plot.X</code> for a single X-axis batch, or two Sweep nodes (X and Y) to <code>XY Plot.X/Y</code> for an n×n grid; feed <code>XY Plot.SCRIPT</code> into <code>KSampler (Efficient) 💬ED.script</code>. See <a href="XY_LORA_SWEEP_ED.md">XY_LORA_SWEEP_ED.md</a> and <a href="XY_LORA_PLOT_ED.md">XY_LORA_PLOT_ED.md</a>.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>XY Plot (ED)</b></summary>
  <ul>
    <p></p>
    - ED-owned XY script composer: combines <code>X</code> / <code>Y</code> axes with <code>grid_spacing</code>, <code>XY_flip</code>, <code>Y_label_orientation</code>, <code>cache_models</code> and <code>ksampler_output_image</code> (<code>Images</code> / <code>Plot</code> / <code>Plot+Image</code>). Outputs a <code>SCRIPT</code> for <code>KSampler (Efficient) 💬ED</code>.<p></p>
    - With <code>apply_normalizer=true</code> on the connected Sweep/Plot axes, <code>KSampler (Efficient) 💬ED</code> prints the per-cell normalizer plan (<code>[XY-ED-NORM] ... effective stack</code>) and returns the labeled grid through <code>XY_PLOT_IMAGE</code>.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>SUPIR 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/user-attachments/assets/ef20c2cf-e0fa-4505-a432-50a97d0cb7f4" width="400">
    </p>
    - An addon for ComfyUI-SUPIR. While SUPIR excels at High-res Fix, it normally requires six nodes, but this addon reduces them to just two.<p></p>
    - SUPIR requires a dedicated model. For downloading the model and more details, refer to <a href="https://github.com/kijai/ComfyUI-SUPIR">this link</a><p></p>
    - Installation of <a href="https://github.com/kijai/ComfyUI-SUPIR">ComfyUI-SUPIR</a> is required.<p></p>
    - Example video<p></p>
  <video  src="https://github.com/kijai/ComfyUI-SUPIR/assets/40791699/5cae2a24-d425-462c-b89d-df7dcf01595c"  controls>Example video </video> 
  </ul>
  </details>

　

## **Installation:**
1. In Manager > Custom Node Manager > Search, install the following:

   [**ComfyUI Impact Pack**](https://github.com/ltdrdata/ComfyUI-Impact-Pack)  (Optional)

   [**ComfyUI Impact Subpack**](https://github.com/ltdrdata/ComfyUI-Impact-Subpack)  (Optional)

   [**ComfyUI-Custom-Scripts**](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)  (Optional)

   [**ComfyUI_UltimateSDUpscale**](https://github.com/ssitu/ComfyUI_UltimateSDUpscale)  (Optional)

   [**rgthree-comfy**](https://github.com/rgthree/rgthree-comfy)  (Optional compatibility adapters only)

   [**efficiency-nodes-comfyui**](https://github.com/jags111/efficiency-nodes-comfyui)  (Optional legacy workflow compatibility only)

   [**efficiency-nodes-ED**](https://github.com/NyaamZ/efficiency-nodes-ED)  (This Nodes)

   [**ComfyUI-ImageGallery-ED**](https://github.com/NyaamZ/ComfyUI-ImageGallery-ED)  (It's more convenient when used together)

   [**ComfyUI_BiRefNet_ll**](https://github.com/lldacing/ComfyUI_BiRefNet_ll)  (Optional)

   [**z-tipo-extension**](https://github.com/KohakuBlueleaf/z-tipo-extension)  (Optional)

   [**A8R8 ComfyUI Nodes**](https://github.com/ramyma/A8R8_ComfyUI_nodes)  (Optional)


2. After installation > restart >
   Run <code>ComfyUI\custom_nodes\efficiency-nodes-ED\start.bat</code>

3. Optional self-check: `install.py` verifies the plugin's required files (core nodes, LoRA nodes, frontend `js`, etc.) and does not depend on other custom node packages; tests live in `tests/` and can be run from the plugin folder with
   `python -m unittest discover -s tests -t . -p "test_*.py"`.

　

## ***How to fix errors***

- The issue where the <code>steps</code> in FaceDetailer 💬ED and Ultimate SD Upscale 💬ED gets fixed unexpectedly is caused by this node: Int Holder 💬ED.

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0034.png" width="250" style="display: inline-block;"></p>
    
    This node remembers the <code>steps</code> used when generating an image with Sampler (Efficient) 💬ED and stores it in <code>context</code> during Hires Fix. Since FaceDetailer 💬ED and Ultimate SD Upscale 💬ED prioritize using the <code>steps</code> stored in <code>context</code>, it avoids having to input steps manually every time.
    
    If this behavior is unnecessary or if you want to input <code>steps</code> manually, simply mute this node (Ctrl+M) or delete it.


　

## License

This project is licensed under the **GNU General Public License v3.0** (see [`LICENSE`](LICENSE)), the same license as the original [efficiency-nodes-comfyui](https://github.com/jags111/efficiency-nodes-comfyui) by jags111.

Optional companion plugins mentioned above (for example Impact Pack, rgthree-comfy, StarNodes, ComfyUI-Custom-Scripts, z-tipo-extension and ComfyUI-SUPIR) are **not bundled** with this repository and remain under their own licenses. The optional `SUPIR 💬ED` adapter only calls a separately installed ComfyUI-SUPIR; ComfyUI-SUPIR is distributed under a non-commercial license — review it before use.

　

## Known bug
...

