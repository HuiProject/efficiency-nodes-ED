**[[English]](README.md) | [[한국어]](README_KR.md)**

✨🍬一个为 Efficiency Nodes 扩展功能、提升使用体验的扩展包。原版项目见：https://github.com/jags111/efficiency-nodes-comfyui 🍬

**Efficiency Nodes 💬ExtendeD (V8)**
=======

　

## 工作流示例：

- ##### 主工作流

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Main.png" alt=""></div>
      <div class="txt-wrap"><p>(含 EXIF)</p></div>
  </div>

- ##### 区域工作流

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Regional.png" alt=""></div>
      <div class="txt-wrap"><p>(含 EXIF)</p></div>
  </div>

- ##### Flux 工作流

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Flux.png" alt=""></div>
      <div class="txt-wrap"><p>(含 EXIF)</p></div>
  </div>

- ##### Qwen 工作流

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Qwen.png" alt=""></div>
      <div class="txt-wrap"><p>(含 EXIF)</p></div>
  </div>

- ##### LoRA Weight Normalizer / Random Selector + XY Sweep / XY Plot 演示工作流（JSON）

  [`workflows/`](workflows/) 目录内置三个精简、可直接加载的示例工作流。它们**仅使用 ComfyUI 核心节点 + `efficiency-nodes-ED`**（无需其他自定义节点包），并以一个 6 行的 MOSS LoRA 栈作为示例。

  | 演示 | 工作流文件 | 演示内容 |
  |---|---|---|
  | 单 X 轴扫描 | [`ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json`](workflows/ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json) | `XY Input: LoRA Sweep 💬ED`，`batch_count=4`、`axis=X Model`、`apply_normalizer=true`；仅连接 `XY Plot.X`（`Y` 留空）。被排除的 `figz_style`（行倍率 `0.50`）扫描 `0.2→0.8` → 各单元最终值 **0.10 / 0.20 / 0.30 / 0.40**。`min_strength_map=0.05` 将纳入的 `0.40→0.10`、`0.20→0.05`；`4step` 保持 `1.00`。 |
  | XY n×n 网格 | [`ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json`](workflows/ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json) | 两个 Sweep 节点（`X Model` 与 `Y Model`，各 `batch_count=3`、`apply_normalizer=true`）接入 `XY Plot.X/Y` → **3×3** 网格。`target_weight=2.00` 按单元重新缩放纳入的 LoRA 行；被排除的 `4step=1.00` 与 `figz_style = 0.80 × 0.50 = 0.40` 不计入总和。`rounding_normalize` 与 `rounding_exclude` 均为保留 2 位小数。 |
  | 线性 Normalizer → Random Selector | [`ED_LoRA_Random_Selector_Demo.json`](workflows/ED_LoRA_Random_Selector_Demo.json) | `Power Lora Loader ED.LORA_PIPE → LoRA Weight Normalizer → LoRA Random Selector → Context Big → KSampler`：Normalizer 输出 `LORA_PIPE`（归一化强度 + 锁定元数据）；Selector 读取该管道，从 5 个 Normalize LoRA 中随机抽 2 个（`use_normalizer_excludes=true`、`lora_count=2`、`Model1=0.2~0.8`、`Model2=0.3~0.7`、2 位小数、`random_seed=0`），被锁定的 `4step` 固定 `1.0`，其余 3 行保留归一化基线（`1.2 / 0.6 / 0.3`）。输出 `SEED` (STRING) 与 `SELECTED` (STRING)。 |

  **加载方法：** 将 JSON 文件拖到 ComfyUI 画布上，或复制到 `ComfyUI/user/default/workflows/`，按 `Ctrl+F5` 刷新后从工作流列表打开，然后执行队列。每次运行都会保存各个单独单元以及带标签的 `XY_PLOT_IMAGE` 网格图（`XY Plot` → `ksampler_output_image = Plot+Image`）。

  **演示所展示的映射规则**（同样适用于你自己的 LoRA 栈）：

  - `LoRA Weight Normalizer ED` 会自动读取 `Power Lora Loader ED.LORA_PIPE` 中已启用的栈，无需再次填写 LoRA 名称与强度。
  - **排除行**最终强度 = `Power Loader 强度 × exclude_lora_N_strength`。倍率位于每条排除栏右侧（默认 `1.00`，范围 `0–10`，箭头步进 `0.05`；`0` 表示跳过该 LoRA）。排除行**不**参与归一化求和。
  - **`min_strength_map > 0`**（归一化模式，参数栏高亮为黄色）：纳入行中最小的原始强度会映射为 `min_strength_map`，其余纳入行按比例缩放：`applied = min_strength_map × source / min_source`（例如 `0.20→0.05`、`0.40→0.10`）。它的优先级高于 `target_weight`，因此缩放时忽略 `target_weight`；不影响排除行与 `blend` 比例。
  - **`min_strength_map = 0`**（关闭）：纳入行按 `applied = source × target_weight / included_total` 缩放。
  - `rounding_normalize` 与 `rounding_exclude` 各自独立地将应用后的强度按四舍五入保留 1 位或 2 位小数。启用舍入后，应用后的总和会在 `target_weight` 附近浮动（例如 `0.128→0.13`、`0.256→0.26`）。
  - Sweep/Plot 上的 `apply_normalizer=false` 保持原始 ED 行为（仅覆盖扫描目标强度；XY 单元内绕过 Normalizer）。设为 `true` 时该开关栏变黄，并在每个单元中套用当前生效的 Normalizer 设置。
  - Normalizer 的 `INFO` 输出（通过核心 `PreviewAny` 显示）会报告计数、映射系数、舍入情况以及静态 Power Loader 栈摘要。XY 的逐单元映射会以 `[XY-ED-NORM] ... effective stack` 打印到控制台，并显示在网格标签中。

  **内置示例使用的模型文件**（示例文件名——如有需要可替换为本地对应模型）：

  - `models/unet/moss_base_turbo_v1.1_int8_convrot.safetensors`
  - `models/text_encoders/moss_sft_txt_qwen3.5_9b_int8_convrot.safetensors`（`CLIPLoader`：类型 `moss_image`，设备 `cpu`）
  - `models/vae/flux2-vae.safetensors`
  - `models/loras/Moss/` 下的六个示例 LoRA：`moss_sft_4step_chk60000_rank_64_lora_comfyui`、`figz_style-Moss`、`cinevivid_mossV1`、`cinematic_fantasy_moss_v3`、`realistic_v1`、`3dcharacter-moss`。

  **演示工作流用到的插件与节点：**

  | 插件 | GitHub | 演示中使用的节点 |
  |---|---|---|
  | ComfyUI（核心） | https://github.com/comfyanonymous/ComfyUI | `UNETLoader`、`CLIPLoader`、`VAELoader`、`CLIPTextEncode`、`ConditioningZeroOut`、`EmptyFlux2LatentImage`、`PreviewAny` |
  | efficiency-nodes-ED（本扩展包） | https://github.com/NyaamZ/efficiency-nodes-ED | `Power Lora Loader 💬ED (LORA_STACK)`、`LoRA Weight Normalizer 💬ED`、`Context Big 💬ED`、`XY Input: LoRA Sweep 💬ED`、`XY Plot`、`KSampler (Efficient) 💬ED` |

  打开或运行这两个 JSON 工作流不需要任何其他第三方自定义节点。

  **相关节点、参考与致谢（可选——演示并不依赖）：**

  | 项目 / 节点 | GitHub | 关系 |
  |---|---|---|
  | Efficiency Nodes（原版） | https://github.com/jags111/efficiency-nodes-comfyui | 本 ED 扩展包所扩展的原始 Efficiency Nodes 项目（Efficient Loader / KSampler Efficient / XY Plot 概念来源）。 |
  | StarNodes — Star Dynamic LoRA Weight (`StarLoraWeightNormalizer`) | https://github.com/Starnodes2024/ComfyUI_StarNodes | `LoRA Weight Normalizer ED` 的 normalize/blend 加权语义参考。ED 节点自动读取 LoRA 栈，并增加逐行排除开关 + 强度倍率、`min_strength_map`、分离式舍入与 `INFO` 输出。 |
  | ComfyUI-LoRA-Optimizer — LoRA AutoTuner / LoRA Optimizer / Merge Selector | https://github.com/ethanfel/ComfyUI-LoRA-Optimizer | 相关的 LoRA 栈优化 / 自动调参工具；为可选项，**未**用于这些演示。其适配器校验可能拒绝包含额外 `*.norm.w_norm` 张量的 MOSS LoRA。 |
  | rgthree-comfy | https://github.com/rgthree/rgthree-comfy | `RGTHREE_CONTEXT` 套接字谱系及可选 context 工具的来源；这些演示中的 ED `Context Big 💬ED` 节点由本扩展包提供。 |
  | ComfyUI-Custom-Scripts | https://github.com/pythongosssss/ComfyUI-Custom-Scripts | 可选的 `ShowText`（`pysssss`）文本预览；演示改用核心 `PreviewAny` 显示 Normalizer 的 `INFO` 输出。 |

  更多文档：[`LORA_WEIGHT_NORMALIZER_ED.md`](LORA_WEIGHT_NORMALIZER_ED.md)、[`LORA_RANDOM_SELECTOR_ED.md`](LORA_RANDOM_SELECTOR_ED.md)、[`XY_LORA_SWEEP_ED.md`](XY_LORA_SWEEP_ED.md)、[`XY_LORA_PLOT_ED.md`](XY_LORA_PLOT_ED.md)、[`POWER_LORA_LOADER_ED.md`](POWER_LORA_LOADER_ED.md)。



　

## **基础概览：**



- ## Context（上下文）：

  与原版 Efficiency Nodes 不同，💬ED 节点之间传递的是 <code>context</code> 链接。

  可以把 `context` 链接理解为把 `model`、`clip`、`vae`、`conditioning` 等多条链接打包在一起的“链接束”。

  

  - 搭建工作流时，可能会变成下面这样像意大利面一样杂乱的连线：

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0001.jpg" width="600" style="display: inline-block;">
    </p>

  - 使用 `context` 链接后就会简化成这样：

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0002.png" width="600" style="display: inline-block;">
    </p>

  - 它并不限于 💬ED 节点——其他节点也可以使用。

    <div id="wrap">
        <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0003.png" alt=""></div>
        <div class="txt-wrap"><p>(含 EXIF)</p></div>
    </div>

  - Efficient Loader 💬ED 输出的 `context` 链接包含以下内容：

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
                        <td>实则存放 batch_size</td>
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
                        <td>图像宽度</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">clip_height</th>
                        <td>图像高度</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">text_pos_g</th>
                        <td>正向提示词</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">text_neg_g</th>
                        <td>负向提示词</td>
                    </tr>
                    <tr>
                        <th style="background-color:Gray;">mask</th>
                        <td></td>
                    </tr>
                </tbody>
            </table>
    </div>

　

- ## 检查点、LoRA 与 Embedding 缩略图：

  Efficient Loader 💬ED、LoRA Stacker 💬ED 与 Embedding Stacker 💬ED 在选择模型时会显示缩略图。

   

  - 缩略图样式

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0006.png" alt="" width="600" style="display: inline-block;"></p>

  - 树形样式

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0007.png" alt="" width="600" style="display: inline-block;"></p>

  - 可在 设置 > 外观 > Thumbnails > 💬ED Thumbnails display mode 中选择样式

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0008.png" width="600" style="display: inline-block;">
    </p>

  - 缩略图初始可能不会显示。启用方法：

    点击 Efficient Loader 💬ED 或 LoRA Stacker 💬ED 节点控件中的 ℹ️。
     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0046.png" width="500" style="display: inline-block;"></p>

    点击 <code>fetch info from civitai</code> 之后，

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0017.png" width="500" style="display: inline-block;"></p>

    点击底部的 <code>Use as preview</code> 按钮保存。（也可以直接指定带 .jpg 或 .png 后缀的模型文件名）

     <p></p>
	 
  - 如果 设置 > pyssss > Model Info > Model Info - Image Preview Max NSFW Level 设为 PG 或 PG13，则视为不使用 pyssss 的 Model Info。点击 <code>fetch info from civitai</code> 时，SHA 与 TXT 文件会被删除。
    

　



- ## 通配符（Wildcards）：

  Efficiency Nodes 💬ED 支持通配符。

   

  - ### 用法

    - 在 Get booru Tag 💬ED 中使用 `Select to add wildcard` 可方便地添加通配符。

      <p align="left">
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0009.png" width="400" style="display: inline-block;">
      </p>

    - 通配符与 Impact Pack 共享：`ComfyUI\custom_nodes\comfyui-impact-pack\wildcards`
    - 支持所有常见通配符语法。也支持 LoRA，但不允许在通配符内部嵌套通配符。
    - LoRA 可使用以下格式：`<lora:File>`、`<lora:File:0.7>` 或 `<lora:File:0.2:0.4>`。
    - LoRA 的 “File” 名称可在 LoRA 信息界面的 File 项中查看。
    - 通配符编码由 Efficient Loader 💬ED 处理，因此并非必须使用 Get booru Tag 💬ED。
    - 支持注释：`#`、`//`、`/* */`。

    

  - ### 顺序通配符

    - 在 Get booru Tag 💬ED 的 `text_b` 字段中写入 `__wildcard__#ASC0`。

      <p align="left">
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0010.png" width="400" style="display: inline-block;">
      </p>

    - `#ASCXX` 从指定数字向上递增（达到最大值时停止）。

    - `#DSCXX` 从指定数字向下递减（降到 0 时停止）。
      （如果不确定最大值，可用 `#DSC1000` 作为粗略估计。）

    - `#FIXXX` 固定该值

    - 顺序通配符仅支持 Get booru Tag 💬ED。
    

　

- ## 区域提示词（Regional Prompt）：

  区域提示词允许为特定区域使用不同的提示词。（[区域工作流](https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_regional.png)）

  需要安装 [**A8R8 ComfyUI Nodes**](https://github.com/ramyma/A8R8_ComfyUI_nodes)。

  

  - ### 区域提示词 - 文生图

    1. 右键 Regional Stacker 💬ED，输入宽高比，然后点击 `Create empty image`。这会自动把尺寸填入 Efficient Loader 💬ED，并将一张空白图像加载到与 Regional Script 💬ED 相连的 `Load Image` 中。

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0011.png" width="300" style="display: inline-block;">
       </p>

    2. 用蒙版定义区域并写入提示词。（如有需要可挂载 LoRA Stacker 💬ED。）

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0012.jpg" width="800" style="display: inline-block;">
       </p>

    3. 写入基础提示词并执行队列。

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0013.png" width="700" style="display: inline-block;">
       </p>

    4. 结果：

       <div id="wrap">
           <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0014.png" alt="" width="400" style="display: inline-block;"></div>
           <div class="txt-wrap"><p>(含 EXIF)</p></div>
       </div>
        
       

  - ### 区域提示词 - 图生图

    1. 如果已安装 [ComfyUI-ImageGallery-ED](https://github.com/NyaamZ/ComfyUI-ImageGallery-ED)，双击图片即可打开图库。

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0015.png" width="600" style="display: inline-block;">
       </p>

    2. 点击红色区域，把当前图像加载到与 Regional Script 💬ED 相连的 `Load Image` 中。

    3. 定义蒙版、写入提示词并执行队列。
    

　

- ## ControlNet：

  将 `Control Net Stacker` 挂载到 Efficient Loader 💬ED 以使用 ControlNet。

  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0016.png" width="800" style="display: inline-block;">
  </p>

  ControlNet 与 Regional Script 可以同时使用。

　

- ## Get booru Tag：

  1. 如果在 Danbooru 或 Gelbooru 看到喜欢的图片，复制它的 URL：

     <p align="left">
       <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0018.jpg" width="600" style="display: inline-block;">
     </p>

  2. 粘贴到 `Get booru Tag 💬ED` 的 `url` 字段：

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0019.png" width="500" style="display: inline-block;"></p>

  3. 标签会实时提取（注释以 `/* */` 标记）：

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0020.png" width="500" style="display: inline-block;"></p>
     支持的 booru 网站：
  
     - [danbooru](https://danbooru.donmai.us)
  
     - [gelbooru](https://gelbooru.com)
  
     - [aibooru](https://aibooru.online)
  
     - [safebooru](https://safebooru.org)
  
     - [xbooru](https://xbooru.com)
  
     - [yande.re](https://yande.re)
	   
       
  
  

  4. 标签太多而感到眼花缭乱时，可以使用 `Get booru Tag 💬ED` 节点中的 <code>Group tags by category</code> 控件。

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0042.png" width="500" style="display: inline-block;"></p>

  5. 点击后标签会按类别分组。

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0043.png" width="500" style="display: inline-block;"></p>

  6. 输入 `text_a` 与 `text_c` 会简单合并后作为 `text` 输出。

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0044.png" width="500" style="display: inline-block;"></p>

　

- ## Set_seed_cfg_sampler：

  `KSampler (Efficient) 💬ED`、`FaceDetailer 💬ED`、`Ultimate SD Upscale 💬ED` 等节点带有 `set_seed_cfg_sampler` 控件。

  在 `Efficient Loader 💬ED` 中一次性配置 `seed`、`cfg`、`sampler` 与 `scheduler`——无需重复设置。

  - `from context`：使用 `Efficient Loader 💬ED` 输出的 `context` 中的设置。
  - `from node to ctx`：将当前节点设置导出到 `context`。
  - `from node only`：仅使用当前节点设置，不写入 `context`。

  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0023.png" width="400" style="display: inline-block;">
  </p>

　

- ## XY Plot：

  XY 图表有助于寻找最佳设置（例如 `cfg` 或 `sampler`）。

  1. 右键 `KSampler (Efficient) 💬ED` > `Add script` > `XY plot`。

     <p align="left">
       <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0024.png" width="500" style="display: inline-block;">
     </p>
  
  2. 将 `ksampler_output_image` 设为 `Plot`。

     右键 `XY plot` > `Add X input` > `XY Input: Sampler/Scheduler`

     右键 `XY plot` > `Add Y input` > `XY Input: Sampler/Scheduler`

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0025.png" width="500" style="display: inline-block;"></p>

  3. 执行队列即可一眼看出最佳设置：

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0026.jpg" width="700" style="display: inline-block;"></p>

　

- ## Refiner 脚本：

  改编自 `KSampler (Advanced)`。

  

  - ### 使用场景

    1. Hires Fix（高清修复）

       - 相比 `Ultimate SD Upscale 💬ED` 更快，失真更少。
       
    2. 使用不同模型细化：
       - 调整色彩、质感等。
    
    
    
  - ### 使用 Refiner Script 进行 Hires Fix
  
    1. 使用 `Load Image 💬ED` 放大 2 倍（配合 `upscale_method` 与 `keep_proportions`）。
  
       （将 <code>keep_proportions</code> 设为 2x 会自动调整 <code>width</code> 和 <code>height</code>，无需手动输入。）
  
       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0035.png" width="400" style="display: inline-block;">
       </p>
  
    2. 右键 `KSampler (Efficient) 💬ED` > `Add script` > `Refiner Script 💬ED`。
  
       设置 `steps`、`denoise` 与 `start_at_step`。
  
       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0036.png" width="600" style="display: inline-block;">
       </p>

    3. 可以将 LoRA Stacker 💬ED 挂载到 Refiner Script 💬ED 上。

       （这是细化阶段额外使用的 LoRA。如果加载了不同的模型，则只会使用这个 LoRA。例如 Hires Fix 之后角色变形或比例看起来不对时，使用像 [这个](https://civitai.com/models/1461427) 的 LoRA 有助于改善效果。）

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0045.png" width="600" style="display: inline-block;">
       </p>

    4. 运行队列。
  
       <div id="wrap">
           <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0037.png" alt="" width="400" style="display: inline-block;"></div>
           <div class="txt-wrap"><p>(含 EXIF)</p></div>
       </div>

　



- ## 💬ED 节点说明：

  <details>
      <summary><b>Efficient Loader 💬ED</b></summary>
  <ul>
          <p></p>
      <li>将 Load Checkpoint、CLIP Set Last Layer、Empty Latent Image 与 Repeat Latent Batch 合并为一个节点，并增强功能。<br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0021.png" width="250" style="display: inline-block;">
        </li>
      <p></p>
      <li>一键在 <code>Txt2Img</code>、<code>Img2Img</code> 与 <code>Inpaint</code> 之间切换。<br><i>(<code>Txt2Img</code> 模式会自动将相连的 KSampler (Efficient) 💬ED 的 denoise 设为 1。)</i><br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0047.png" width="250" style="display: inline-block;">
        </li>
      <p></p>
      <li><code>Inpaint(MaskDetailer)</code> 模式：使用 Impact Pack 的 MaskDetailer 获得更佳质量（避免劣化）<br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0048.png" width="250" style="display: inline-block;">
        </li>
      <li>将 seed、cfg、sampler 与 scheduler 保存到 <code>context</code>，供其他节点复用。</li>
      <li>点击检查点上的 ℹ️ 可查看模型信息。（需先运行 <code>fetch info from civitai</code>。）
        <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0053.png" width="250" style="display: inline-block;"><br>
          <i>(运行 <code>fetch info from civitai</code> 时，大模型首次搜索哈希值可能加载较慢。建议首次运行时点击一次 “<code>Use as preview</code>”。)</i><br></p>
      </li>																																													 
      <p></p>
      <li>右键菜单：<br>
          <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0049.png" width="150" style="display: inline-block;">
          <p> <code>📐 Aspect Ratio...</code> 用预设比例自动填入 <code>image_width</code>/<code>image_height</code>（◆ = 推荐）。<br>
            <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/f92fdd33-ddcb-4b42-904c-4c67a52e4aa0" width="250" style="display: inline-block;"><br></p>
      </li>
      <p></p>
      <li>Tiled VAE 编码<br>
          <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/b160f24f-09f6-460f-a1a4-e906077ff61b" width="300" style="display: inline-block;"><br>
            - 在属性面板中将 <code>Use tiled VAE encode</code> 设为 true 即可启用 Tiled VAE<br>
      </li>
      <p></p>
      <li>支持 <code>lora_stack</code> 与 <code>cnet_stack</code> 连接。</li>
      <p></p>
      <li>在属性面板中，可通过 <code>Token normalization</code> 与 <code>Weight interpretation</code> 配置提示词 <a href="https://github.com/BlenderNeko/ComfyUI_ADV_CLIP_emb">编码方式</a>。</li>
      <p></p>
      <li><code>Use Latent Rebatch</code>（默认 true）用于分批处理以保持稳定。</li>
      <p></p>
      <li><code>Clip skip=0</code> 表示禁用 CLIP skip。</li>
      <p></p>
  </ul>
  </details>
  <details>
      <summary><b>KSampler (Efficient) 💬ED</b></summary>
  <p></p>
  <ul>
  - 已修改为可接受 <code>context</code> 输入。将采样图像输出到 <code>CONTEXT</code> 与 <code>OUTPUT_IMAGE</code>；将 <code>steps</code> 输出到 <code>STEPS_INT</code>。<p></p>
  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0022.png" width="500">
  </p>
      <p></p>   
      <p></p>
      <li>Tiled VAE 解码<br>
        - 在属性面板中启用 <code>Use tiled VAE decode</code>，适合大图<br>
      </li>
  </ul>
  </details>
  <details>
      <summary><b>Inpaint(MaskDetailer) 模式</b></summary>
  <ul>
  <p></p>
  - 在 Efficient Loader 💬ED 中选择 Inpaint (MaskDetailer) 模式时，Efficient Sampler 💬ED 会切换到 Mask Detailer 模式。<p></p>
  - 集成 Impact Pack 的 MaskDetailer，获得良好质量。<p></p>
  <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/09e4dfd2-e1f7-4118-8bb2-2adcdca236d0" width="400">
  </p>
  - 可在属性面板中配置 <code>drop size, cycle, inpaint model, noise mask feather</code>。<p></p>
  </ul>
  </details>
  <details>
      <summary><b>Load Image 💬ED</b></summary>
  <ul>
  <p></p>
  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0026.png" width="400">
  </p>
  - 合并了图片加载与放大功能。可从元数据中提取提示词文本。<p></p>
  <li>放大：在 <code>upscale_method</code> 中选择方法，输入 <code>width</code>/<code>height</code>。<br>
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0027.png" width="400"><br>
  </li>
  <li>可使用 <code>keep_proportions</code> 在保持宽高比的同时放大图像。</li>
  <li>1.5x、2x 或 3x 这类值会忽略 <code>width</code> 与 <code>height</code> 设置，并根据宽高比自动调整尺寸。</li>
  <li><code>based on width</code> 会保持指定的 <code>width</code>，并根据宽高比自动调整高度。</li>
  <p></p>
  - 执行队列时，提示词与 seed 会如下显示。<br>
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
  - 修改版 Save Image 节点，带有 <code>context</code> 输入与声音提醒。<p></p>
  <li>在属性面板中切换声音（Play sound、Sound Volume 0–1；<b>Play sound 默认关闭</b>，标题 <code>🔕ED</code> 表示关闭、<code>🔔ED</code> 表示开启；旧存档首次加载会把旧默认的开启迁移为关闭，之后手动开启会被保留）。<br>
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/946fcc7f-6a06-4377-bfde-4516d616bd55" width="500"><br>
  </li>
  <p></p>
  <li>要更换提示音，请替换 <code>efficiency-nodes-comfyui\js\assets\notify.mp3</code> 文件。</li>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Stacker 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0051.png" width="300">
    </p>
    - 最多可同时加载 9 个 LoRA。<p></p>
    <p></p>
    <li>带预览的文件夹式二级菜单<br>
      <img src="https://github.com/user-attachments/assets/2e98c870-1d8f-407d-83da-953c6ab13e87" width="300"><br>
    </li>
    <p></p>
    <li>点击开关按钮可单独启用或禁用各个 LoRA。<br>
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0054.png" width="300"><br>
    </li>
    <p></p>
    <li>点击 LoRA 控件中的 ℹ️ 可方便地查找触发词（Trained Words），如下图所示。<br>	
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
    - 作为一项简单功能，Efficient Loader 💬ED 会将 embedding 字符串追加到正向与负向提示词的末尾。<br><br>
    <p></p>
    <li>仅与 Efficient Loader 💬ED 配合使用。</li>
    <p></p>
    <li>与 LoRA Stacker 一样，点击选择窗口中的 ℹ️ 即可查看信息。</li>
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
    - 当 Efficient Loader 💬ED 的 <code>Use Latent Rebatch</code> 设为 true 时，由该节点处理通配符。<br>
    <i>(它是为了让每个批次分别应用通配符而创建的。)</i><br>
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0029.png" width="600">
    <p></p>
    <li>外观与 Context 节点相似，功能也相同。</li>
    <p></p>
    <li>在属性面板中将 <code>Turn on Apply Lora</code> 设为 true，可以延迟 LoRA 的应用时机。<br>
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
    - 修改版 TIPO 节点，可接受 <code>context</code> 作为输入。<p></p>
    - 这是一个随机生成提示词的节点。详情请参考 <a href="https://github.com/KohakuBlueleaf/z-tipo-extension">此链接</a>。<p></p>
    - 使用它需要安装 z-tipo-extension。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Regional Stacker 💬ED, Regional Script 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0038.png" width="500">
    </p>
    - 用于区域提示词的节点。<p></p>
    - Regional Script 💬ED 中的 <code>url</code> 与 Get booru Tag 💬ED 中的 <code>url</code> 功能相同。可从 Gelbooru 或 Danbooru 获取标签。<p></p>
    - Regional Script 💬ED 支持通配符输入。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Refiner Script 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0039.png" width="300">
    </p>
    - 为 KSampler (Efficient) 💬ED 节点添加细化过程的节点。<p></p>
    - 通过连接 Load Checkpoint 节点，可以像下面这样使用不同模型进行细化。<br><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0040.png" width="500"><p></p>
    - 将 <code>ignore_batch_size</code> 设为 true 表示忽略 <code>ibatch_size</code>，只运行一次。<p></p>
    - <code>do_refine_only</code> 设为 true 表示只做细化；设为 false 则先采样图像，再进行细化。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Int Holder 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0033.png" width="400">
    </p>
    - 记住使用 KSampler (Efficient) 💬ED 生成图像时的 <code>steps</code>，并在运行 Hires Fix 时将其存入 <code>context</code> 的节点。<p></p>
    - 如果 <code>context</code> 中存在 <code>steps</code>，FaceDetailer 💬ED 与 Ultimate SD Upscale 💬ED 会优先使用它。<p></p>
    - 这个节点是为了避免每次手动输入 <code>steps</code> 的麻烦而创建的。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>FaceDetailer 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/3c79367f-e2f7-4f3c-bffe-48be9a6627c9" width="250">
    </p>
    - 来自 Impact pack 的 FaceDetailer 扩展。<p></p>
    - 修改为可接受 <code>context</code> 作为输入的版本。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>MaskDetailer 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/87bbd155-8b06-423d-b8e8-04a8f55b223d" width="250">
    </p>
    - 来自 Impact pack 的 MaskDetailer 扩展。<p></p>
    - 修改为可接受 <code>context</code> 作为输入的版本。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Detailer (SEGS) 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/c538b972-0e14-4b53-861d-ed0f78da0248" width="250">
    </p>
    - 来自 Impact pack 的 Detailer (SEGS) 扩展。<p></p>
    - 修改为可接受 <code>context</code> 作为输入的版本。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Ultimate SD Upscale 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/34fc20e4-8577-4716-9197-f63a31a6a31f" width="200">
    </p>
    - Ultimate SD Upscale 扩展。<p></p>
    - 修改为可接受 <code>context</code> 作为输入的版本。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Power Lora Loader 💬ED (LORA_STACK)</b></summary>
  <ul>
    <p></p>
    - 扩展版 LoRA 栈加载器，带有启用开关、独立的 Model / CLIP 强度与预览。输出 <code>CONTEXT</code>、<code>LORA_PIPE</code>、<code>MODEL</code>、<code>CLIP</code> 与 <code>LORA_STACK</code>；下游的 ED XY 与 Normalizer 节点会从 <code>LORA_PIPE</code> 读取不可变栈。<p></p>
    - 详见 <a href="POWER_LORA_LOADER_ED.md">POWER_LORA_LOADER_ED.md</a>。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Weight Normalizer 💬ED</b></summary>
  <ul>
    <p></p>
    - 自动读取 <code>Power Lora Loader ED.LORA_PIPE</code> 中已启用的 LoRA 栈，输出重新映射后的 <code>MODEL</code>、详细的 <code>INFO</code> 文本报告，以及携带最终有效强度与排除行锁定信息的 <code>LORA_PIPE</code>（可线性接到 <code>LoRA Random Selector 💬ED</code> 或 <code>Context Big.lora_pipe</code>）。它复刻 Star LoRA Weight Normalizer 的 <code>normalize</code> / <code>blend</code> 行为，而无需重复填写 LoRA 行。<p></p>
    - 参数：<code>mode</code>（<code>normalize</code> / <code>blend</code>）、<code>min_strength_map</code>（0 = 关闭；&gt;0 时将最小的纳入强度按比例映射为该值，且优先级高于 <code>target_weight</code>；参数栏变黄）、<code>target_weight</code>、<code>rounding_normalize</code> 与 <code>rounding_exclude</code>（关闭 / 1 位小数 / 2 位小数，相互独立），以及 <code>exclude_count</code> 与动态排除行（<code>exclude_lora_N</code> 开关栏 + <code>exclude_lora_N_strength</code> 倍率，默认 <code>1.00</code>）。<p></p>
    - 排除行不计入归一化求和，按 <code>Power Loader 强度 × 行倍率</code> 应用（例如 <code>0.80 × 0.50 = 0.40</code>）。<code>LORA_PIPE</code> 在 normalize 模式携带全部行的最终强度（参与行=归一化/映射/舍入后；排除行=倍率后），blend 模式携带固定的排除行；并附 <code>ed_locks</code> 让下游 Selector 不随机排除行且不重复乘倍率。在 XY Sweep/Plot 中，启用 <code>apply_normalizer</code> 开关后会对每个单元套用这些规则。<p></p>
    - 详见 <a href="LORA_WEIGHT_NORMALIZER_ED.md">LORA_WEIGHT_NORMALIZER_ED.md</a> 以及内置的 <a href="workflows/ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json">单 X 轴</a> / <a href="workflows/ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json">n×n 网格</a> 演示 JSON。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Random Selector 💬ED</b></summary>
  <ul>
    <p></p>
    - 推荐线性接线 <code>Power Lora Loader ED → LoRA Weight Normalizer ED → LoRA Random Selector ED</code>（或 <code>Power Lora Loader ED.LORA_PIPE → Selector.lora_pipe</code> 直接接）。从上游 <code>ED_LORA_PIPE</code> 随机抽取 <code>lora_count</code> 个 LoRA，按 <code>Model{i}S~Model{i}E</code> 覆盖强度（整数 / 1 / 2 / 3 位小数）。读取上游 Normalizer 的 <code>ed_locks</code>：<code>use_normalizer_excludes=true</code> 时排除行不参与随机并固定保留（Normalizer 已应用的强度），其余行保留管道基线。<code>apply_normalizer</code>（默认 <code>false</code>，<b>开启时参数栏变黄</b>）与 <code>XY Input: LoRA Sweep / LoRA Plot</code> 同语义：开启后用上游 Normalizer 锁元数据中的归一化前原强度（<code>source_strengths</code>）重建“未抽中行=原强度、抽中行=随机强度、排除行=锁定强度”的栈，再按工作流 Normalizer（<code>min_strength_map</code> / <code>target_weight</code> / 舍入 / 排除行不重复乘倍率）映射一次，因此线性接线时随机强度也会被真实映射（例如源 0.2~1.0、<code>min_strength_map=0.05</code> 时随机 1.0 → 0.25）；<code>Power Loader → Selector</code> 也可独立归一化。<code>remove_unselected_loras</code> 为 true 时只保留抽中行 + 固定排除行。<p></p>
    - 输出：<code>MODEL</code>、<code>LORA_PIPE</code>（最终有效栈，继续携带锁定信息）、<code>INFO</code>、<code>SEED</code>（本次实际使用的 seed，STRING）、<code>SELECTED</code>（抽中 LoRA 与强度，<code>name: strength</code>；<code>apply_normalizer=true</code> 且 normalize 模式时为 Normalizer 映射后的最终应用强度）；不是 <code>SCRIPT</code>。<code>random_seed=0</code> 每次重新随机，旧版 Selector→Normalizer / 并线图仍可经 prompt 回退识别。<p></p>
    - 图像元数据：<code>SEED</code> / <code>SELECTED</code> / <code>LORA_PIPE</code> / <code>INFO</code> 可接 <code>Save Image 🔔ED</code>，用 <code>Load Image with LoRA Info 💬ED</code> 或 <code>Load Image 💬ED</code> 读回。详见 <a href="LORA_RANDOM_SELECTOR_ED.md">LORA_RANDOM_SELECTOR_ED.md</a> 与 <a href="IMAGE_LORA_METADATA_ED.md">IMAGE_LORA_METADATA_ED.md</a>。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Load Image with LoRA Info 💬ED / Save Image 🔔ED 元数据</b></summary>
  <ul>
    <p></p>
    - <code>Load Image with LoRA Info 💬ED</code> 是独立打开/上传图片的节点，只有 <code>image</code> 一个输入；输出 <code>IMAGE</code>、<code>MASK</code>、<code>INFO</code>、<code>SEED</code>（INT）、<code>SELECTED_LORAS</code>、<code>ALL_LORAS</code>。优先读取 <code>ed_seed</code> / <code>ed_selected_loras</code> / <code>ed_all_loras</code> / <code>ed_lora_info</code>；缺失时回退解析 A1111 <code>parameters</code> 的 Seed 与 <code>&lt;lora:...&gt;</code>、Selector INFO 的 <code>Selected (...)</code> 段、内嵌 API prompt 中相关 Power Loader / LoraLoader 行（仅源强度）。<code>Load Image 💬ED</code> 也在原 3 个输出后追加同样的 <code>SEED</code> / <code>SELECTED_LORAS</code> / <code>ALL_LORAS</code> / <code>INFO</code>。<p></p>
    - <code>Save Image 🔔ED</code>：<code>output_folder</code> 与 <code>filename_prefix</code> 分离（旧版在 <code>filename_prefix</code> 写目录且 <code>output_folder</code> 留空时自动拆分兼容；支持 <code>%date:...%</code> 占位符）。输出 <code>IMAGE</code>：保存的同时把图像 batch 原样透传给下游节点（预览 / 后处理 / 二次保存）。可选元数据输入：<code>used_seed</code>、<code>lora_pipe</code>、<code>selected_loras</code>、<code>info</code>，以及覆盖用 <code>positive_prompt</code> / <code>negative_prompt</code> / <code>model_name</code>。<p></p>
    - Civitai 自动识别：保存节点从执行 prompt 图自动提取提示词、Steps、CFG、Sampler/Scheduler、Seed、模型与 LoRA 行，写出 A1111 <code>parameters</code>（含 <code>Model hash</code>、<code>Lora hashes</code>、<code>Hashes</code>；AutoV2 = SHA-256 前 12 位十六进制，缓存在 <code>.ed_civitai_hash_cache.json</code>）。把 PNG 拖到 Civitai Gallery → Add Post 即可自动带入提示词、设置与 LoRA/模型链接，无需手动填写 LoRA。详见 <a href="IMAGE_LORA_METADATA_ED.md">IMAGE_LORA_METADATA_ED.md</a>。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>XY Input: LoRA Sweep 💬ED / XY Input: LoRA Plot</b></summary>
  <ul>
    <p></p>
    - <code>XY Input: LoRA Sweep 💬ED</code>：读取 <code>Power Lora Loader ED.LORA_PIPE</code> 的不可变栈的 LoRA 扫描节点。支持 <code>batch_count</code>（单元数量）、<code>axis</code>（<code>X Model</code>、<code>X Clip</code>、<code>Y Model</code>、<code>Y Clip</code>、<code>X Model and Clip</code>、<code>Y Model and Clip</code>）、带 Model/Clip Start–End 范围的动态扫描行，以及 <code>apply_normalizer</code> 布尔开关（默认 <code>false</code>；开启后高亮为黄色，并在每个单元套用 Normalizer 映射）。<p></p>
    - <code>XY Input: LoRA Plot</code>：旧版栈后叠加合成器，带相同的 <code>apply_normalizer</code> 开关；启用后会从原始基础模型 + 完整栈重建单元并执行 Normalizer 映射，而不是在已应用模型的模型上再叠加一份。<p></p>
    - 单 X 轴批次将一个 Sweep 节点连接到 <code>XY Plot.X</code>；n×n 网格则将两个 Sweep 节点（X 与 Y）分别连接到 <code>XY Plot.X/Y</code>；把 <code>XY Plot.SCRIPT</code> 接入 <code>KSampler (Efficient) 💬ED.script</code>。详见 <a href="XY_LORA_SWEEP_ED.md">XY_LORA_SWEEP_ED.md</a> 与 <a href="XY_LORA_PLOT_ED.md">XY_LORA_PLOT_ED.md</a>。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>XY Plot (ED)</b></summary>
  <ul>
    <p></p>
    - ED 自有的 XY 脚本合成器：组合 <code>X</code> / <code>Y</code> 轴与 <code>grid_spacing</code>、<code>XY_flip</code>、<code>Y_label_orientation</code>、<code>cache_models</code> 和 <code>ksampler_output_image</code>（<code>Images</code> / <code>Plot</code> / <code>Plot+Image</code>）。输出供 <code>KSampler (Efficient) 💬ED</code> 使用的 <code>SCRIPT</code>。<p></p>
    - 当所连接的 Sweep/Plot 轴设置 <code>apply_normalizer=true</code> 时，<code>KSampler (Efficient) 💬ED</code> 会打印逐单元的归一化计划（<code>[XY-ED-NORM] ... effective stack</code>），并通过 <code>XY_PLOT_IMAGE</code> 返回带标签的网格图。<p></p>
  </ul>
  </details>
  <details>
    <summary><b>SUPIR 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/user-attachments/assets/ef20c2cf-e0fa-4505-a432-50a97d0cb7f4" width="400">
    </p>
    - ComfyUI-SUPIR 的扩展。SUPIR 擅长高分辨率修复，但通常需要六个节点，而这个扩展只需两个。<p></p>
    - SUPIR 需要专用模型。模型下载及更多信息请参考 <a href="https://github.com/kijai/ComfyUI-SUPIR">此链接</a><p></p>
    - 需要安装 <a href="https://github.com/kijai/ComfyUI-SUPIR">ComfyUI-SUPIR</a>。<p></p>
    - 示例视频<p></p>
  <video  src="https://github.com/kijai/ComfyUI-SUPIR/assets/40791699/5cae2a24-d425-462c-b89d-df7dcf01595c"  controls>示例视频 </video> 
  </ul>
  </details>

　

## **安装：**
1. 在 管理器 > 自定义节点管理器 > 搜索 中安装以下内容：

   [**ComfyUI Impact Pack**](https://github.com/ltdrdata/ComfyUI-Impact-Pack)（可选）

   [**ComfyUI Impact Subpack**](https://github.com/ltdrdata/ComfyUI-Impact-Subpack)（可选）

   [**ComfyUI-Custom-Scripts**](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)（可选）

   [**ComfyUI_UltimateSDUpscale**](https://github.com/ssitu/ComfyUI_UltimateSDUpscale)（可选）

   [**rgthree-comfy**](https://github.com/rgthree/rgthree-comfy)（仅兼容适配器，可选）

   [**efficiency-nodes-comfyui**](https://github.com/jags111/efficiency-nodes-comfyui)（仅旧工作流兼容，可选）

   [**efficiency-nodes-ED**](https://github.com/NyaamZ/efficiency-nodes-ED)（本节点包）

   [**ComfyUI-ImageGallery-ED**](https://github.com/NyaamZ/ComfyUI-ImageGallery-ED)（搭配使用更方便）

   [**ComfyUI_BiRefNet_ll**](https://github.com/lldacing/ComfyUI_BiRefNet_ll)（可选）

   [**z-tipo-extension**](https://github.com/KohakuBlueleaf/z-tipo-extension)（可选）

   [**A8R8 ComfyUI Nodes**](https://github.com/ramyma/A8R8_ComfyUI_nodes)（可选）


2. 安装后 > 重启 >
   运行 <code>ComfyUI\custom_nodes\efficiency-nodes-ED\start.bat</code>

3. 安装自检（可选）：`install.py` 会校验插件自带的必需文件（核心节点、LoRA 节点、前端 `js` 等），不依赖其他自定义节点包；测试位于 `tests/`，可在插件目录运行
   `python -m unittest discover -s tests -t . -p "test_*.py"`。

　

## ***错误修复方法***

- FaceDetailer 💬ED 与 Ultimate SD Upscale 💬ED 中的 <code>steps</code> 意外被固定住的问题，是由这个节点引起的：Int Holder 💬ED。

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0034.png" width="250" style="display: inline-block;"></p>
    
    该节点会记住使用 Sampler (Efficient) 💬ED 生成图像时的 <code>steps</code>，并在 Hires Fix 时存入 <code>context</code>。由于 FaceDetailer 💬ED 与 Ultimate SD Upscale 💬ED 会优先使用 <code>context</code> 中存储的 <code>steps</code>，这样就避免了每次手动输入 steps 的麻烦。
    
    如果不需要这种行为，或想手动输入 <code>steps</code>，只需静音此节点（Ctrl+M）或将其删除。


　

## 许可证

本项目采用 **GNU 通用公共许可证 v3.0**（见 [`LICENSE`](LICENSE)），与原版 [efficiency-nodes-comfyui](https://github.com/jags111/efficiency-nodes-comfyui)（jags111）的许可证一致。

上文提到的可选配套插件（例如 Impact Pack、rgthree-comfy、StarNodes、ComfyUI-Custom-Scripts、z-tipo-extension、ComfyUI-SUPIR 等）**并未随本仓库打包**，各自保留原有许可证。可选的 `SUPIR 💬ED` 适配节点仅调用另行安装的 ComfyUI-SUPIR；ComfyUI-SUPIR 采用非商业许可证，使用前请先阅读其条款。

　

## 已知 bug
...
