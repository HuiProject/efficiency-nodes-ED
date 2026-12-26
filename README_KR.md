**[[English]](README.md) | [[中文]](README_ZH.md)**

✨🍬Efficiency Nodes에 기능을 추가하여 사용자 경험을 향상시키는 확장팩. 오리지널 버전은 https://github.com/jags111/efficiency-nodes-comfyui 에서 확인.🍬

**Efficiency Nodes 💬ExtendeD (V8)**
=======

　

## 워크플로 예제:

- ##### 메인 워크플로

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Main.png" alt=""></div>
      <div class="txt-wrap"><p>(EXIF 있음)</p></div>
  </div>

- ##### 리저널 워크플로

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Regional.png" alt=""></div>
      <div class="txt-wrap"><p>(EXIF 있음)</p></div>
  </div>

- ##### Flux 워크플로

  <div id="wrap">
      <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_Flux.png" alt=""></div>
      <div class="txt-wrap"><p>(EXIF 있음)</p></div>
  </div>

- ##### LoRA Weight Normalizer / Random Selector + XY Sweep / XY Plot 데모 워크플로 (JSON)

  [`workflows/`](workflows/) 폴더에 바로 불러올 수 있는 간결한 예제 워크플로 세 개가 포함되어 있습니다. **ComfyUI 코어 노드 + `efficiency-nodes-ED`만** 사용하며(다른 커스텀 노드 팩 불필요), 샘플로 6행짜리 MOSS LoRA 스택을 사용합니다.

  | 데모 | 워크플로 파일 | 시연 내용 |
  |---|---|---|
  | 단일 X축 스윕 | [`ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json`](workflows/ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json) | `XY Input: LoRA Sweep 💬ED`에 `batch_count=4`, `axis=X Model`, `apply_normalizer=true`; `XY Plot.X`만 연결(`Y`는 비움). 제외된 `figz_style`(행 배율 `0.50`)을 `0.2→0.8`로 스윕 → 셀별 최종값 **0.10 / 0.20 / 0.30 / 0.40**. `min_strength_map=0.05`는 포함된 `0.40→0.10`, `0.20→0.05`로 매핑; `4step`은 `1.00` 유지. |
  | XY n×n 그리드 | [`ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json`](workflows/ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json) | Sweep 노드 두 개(`X Model`, `Y Model`, 각각 `batch_count=3`, `apply_normalizer=true`)가 `XY Plot.X/Y`에 연결 → **3×3** 그리드. `target_weight=2.00`이 셀별로 포함된 LoRA 행을 재조정; 제외된 `4step=1.00`과 `figz_style = 0.80 × 0.50 = 0.40`은 합계에서 제외. `rounding_normalize`/`rounding_exclude` 모두 소수점 2자리. |
  | 선형 Normalizer → Random Selector | [`ED_LoRA_Random_Selector_Demo.json`](workflows/ED_LoRA_Random_Selector_Demo.json) | `Power Lora Loader ED.LORA_PIPE → LoRA Weight Normalizer → LoRA Random Selector → Context Big → KSampler`: Normalizer가 `LORA_PIPE`(정규화 강도 + 잠금 메타데이터)를 출력; Selector가 그 파이프를 읽어 5개 Normalize LoRA 중 2개를 무작위화(`use_normalizer_excludes=true`, `lora_count=2`, `Model1=0.2~0.8`, `Model2=0.3~0.7`, 소수 2자리, `random_seed=0`), 잠긴 `4step`은 `1.0` 고정, 나머지 3행은 정규화 기준값(`1.2 / 0.6 / 0.3`) 유지. `SEED`(STRING), `SELECTED`(STRING) 출력. |

  **불러오는 방법:** JSON 파일을 ComfyUI 캔버스로 드래그하거나 `ComfyUI/user/default/workflows/`에 복사한 뒤 `Ctrl+F5`로 새로고침하고 워크플로 목록에서 연 다음 큐를 실행하세요. 실행할 때마다 개별 셀 이미지와 라벨이 붙은 `XY_PLOT_IMAGE` 그리드(`XY Plot` → `ksampler_output_image = Plot+Image`)가 저장됩니다.

  **데모에서 보여주는 매핑 규칙** (자신의 LoRA 스택에도 동일하게 적용):

  - `LoRA Weight Normalizer ED`는 `Power Lora Loader ED.LORA_PIPE`에서 활성화된 스택을 자동으로 읽으므로 LoRA 이름과 강도를 다시 입력할 필요가 없습니다.
  - **제외 행** 최종 강도 = `Power Loader 강도 × exclude_lora_N_strength`. 배율은 각 제외 바 오른쪽에 있습니다(기본 `1.00`, 범위 `0–10`, 화살표 스텝 `0.05`; `0`이면 해당 LoRA를 건너뜀). 제외 행은 정규화 합계에 **포함되지 않습니다**.
  - **`min_strength_map > 0`** (normalize 모드, 파라미터 바 노란색 강조): 포함된 행 중 가장 작은 원본 강도가 `min_strength_map`으로 매핑되고 나머지 포함 행은 비례해서 스케일됩니다: `applied = min_strength_map × source / min_source` (예: `0.20→0.05`, `0.40→0.10`). `target_weight`보다 우선하므로 스케일링 시 `target_weight`는 무시됩니다; 제외 행과 `blend` 비율에는 영향이 없습니다.
  - **`min_strength_map = 0`** (꺼짐): 포함 행은 `applied = source × target_weight / included_total`로 스케일됩니다.
  - `rounding_normalize`와 `rounding_exclude`는 각각 독립적으로 적용된 강도를 반올림하여 소수점 1자리 또는 2자리로 맞춥니다. 반올림이 켜지면 적용 합계가 `target_weight` 근처에서 변동합니다(예: `0.128→0.13`, `0.256→0.26`).
  - Sweep/Plot의 `apply_normalizer=false`는 기존 ED 동작을 유지합니다(XY 셀 내부에서 Normalizer를 우회하고 스윕 대상 강도만 덮어씀). `true`로 설정하면 해당 스위치 바가 노란색으로 변하고 모든 셀에 활성 Normalizer 설정을 적용합니다.
  - Normalizer의 `INFO` 출력(코어 `PreviewAny`로 표시)에는 개수, 매핑 계수, 반올림 및 정적 Power Loader 스택 요약이 보고됩니다. XY 셀별 매핑은 콘솔에 `[XY-ED-NORM] ... effective stack`로 출력되고 그리드 라벨에 표시됩니다.

  **번들 예제에서 사용하는 모델 파일** (예제 파일명 — 필요하면 로컬 파일로 교체):

  - `models/unet/moss_base_turbo_v1.1_int8_convrot.safetensors`
  - `models/text_encoders/moss_sft_txt_qwen3.5_9b_int8_convrot.safetensors` (`CLIPLoader`: type `moss_image`, device `cpu`)
  - `models/vae/flux2-vae.safetensors`
  - `models/loras/Moss/` 아래 여섯 개 예제 행: `moss_sft_4step_chk60000_rank_64_lora_comfyui`, `figz_style-Moss`, `cinevivid_mossV1`, `cinematic_fantasy_moss_v3`, `realistic_v1`, `3dcharacter-moss`.

  **데모 워크플로에 사용된 플러그인과 노드:**

  | 플러그인 | GitHub | 데모에서 사용하는 노드 |
  |---|---|---|
  | ComfyUI (코어) | https://github.com/comfyanonymous/ComfyUI | `UNETLoader`, `CLIPLoader`, `VAELoader`, `CLIPTextEncode`, `ConditioningZeroOut`, `EmptyFlux2LatentImage`, `PreviewAny` |
  | efficiency-nodes-ED (이 팩) | https://github.com/NyaamZ/efficiency-nodes-ED | `Power Lora Loader 💬ED (LORA_STACK)`, `LoRA Weight Normalizer 💬ED`, `Context Big 💬ED`, `XY Input: LoRA Sweep 💬ED`, `XY Plot`, `KSampler (Efficient) 💬ED` |

  이 두 JSON 워크플로를 열거나 실행하는 데 다른 서드파티 커스텀 노드는 필요하지 않습니다.

  **관련 노드, 참고 자료 및 크레딧 (선택 사항 — 데모에는 필요 없음):**

  | 프로젝트 / 노드 | GitHub | 관계 |
  |---|---|---|
  | Efficiency Nodes (오리지널) | https://github.com/jags111/efficiency-nodes-comfyui | 이 ED 팩이 확장하는 원본 Efficiency Nodes 프로젝트(Efficient Loader / KSampler Efficient / XY Plot 개념의 출처). |
  | StarNodes — Star Dynamic LoRA Weight (`StarLoraWeightNormalizer`) | https://github.com/Starnodes2024/ComfyUI_StarNodes | `LoRA Weight Normalizer ED`의 normalize/blend 가중치 부여 방식의 참고. ED 노드는 스택을 자동으로 읽고 행별 제외 토글 + 강도 배율, `min_strength_map`, 분리된 반올림 및 `INFO`를 추가합니다. |
  | ComfyUI-LoRA-Optimizer — LoRA AutoTuner / LoRA Optimizer / Merge Selector | https://github.com/ethanfel/ComfyUI-LoRA-Optimizer | 관련 LoRA 스택 옵티마이저 / 오토 튜너; 선택 사항이며 이 데모에서는 **사용하지 않습니다**. 어댑터 검증이 추가 `*.norm.w_norm` 텐서를 포함한 MOSS LoRA를 거부할 수 있습니다. |
  | rgthree-comfy | https://github.com/rgthree/rgthree-comfy | `RGTHREE_CONTEXT` 소켓 계통 및 선택적 context 유틸리티의 출처; 이 데모의 ED `Context Big 💬ED` 노드는 이 팩에서 제공합니다. |
  | ComfyUI-Custom-Scripts | https://github.com/pythongosssss/ComfyUI-Custom-Scripts | 선택적 `ShowText`(`pysssss`) 텍스트 미리보기; 데모에서는 대신 코어 `PreviewAny`로 Normalizer `INFO` 출력을 표시합니다. |

  추가 문서: [`LORA_WEIGHT_NORMALIZER_ED.md`](LORA_WEIGHT_NORMALIZER_ED.md), [`LORA_RANDOM_SELECTOR_ED.md`](LORA_RANDOM_SELECTOR_ED.md), [`XY_LORA_SWEEP_ED.md`](XY_LORA_SWEEP_ED.md), [`XY_LORA_PLOT_ED.md`](XY_LORA_PLOT_ED.md), [`POWER_LORA_LOADER_ED.md`](POWER_LORA_LOADER_ED.md).



　

## **기본 개요:**



- ## Context:

  Efficiency Nodes 원본과 다르게 💬ED노드는 <code>context</code> 링크를 주고 받는다.

  <code>context</code> 링크는 <code>model, clip, vae, conditioning</code> 등등 수많은 링크 등을 하나로 묶은 링크 다발이라고 생각하면 된다.

  

  - 워크플로를 만들다 보면 다음처럼 수많은 링크들로 스파게티처럼 만들어져 어질어질한데, 

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0001.jpg" width="600" style="display: inline-block;">
    </p>

  - <code>context</code>링크를 사용하면 간단하게 만들 수 있다.

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0002.png" width="600" style="display: inline-block;">
    </p>

  - 꼭 💬ED노드 사이에만 사용하는 것이 아니라 다른 노드에도 사용할 수 있음.

    <div id="wrap">
        <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0003.png" alt=""></div>
        <div class="txt-wrap"><p>(EXIF 있음)</p></div>
    </div>

  - Efficient Loader 💬ED에서 출력하는 <code>context</code> 링크는 다음이 포함되어 있다.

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
                        <td>대신 batch_size가 들어있음</td>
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

　

- ## 체크 포인트, 로라, 인베딩 썸네일:

  Efficient Loader 💬ED, LoRA Stacker 💬ED, Embedding Stacker 💬ED 에서 모델을 선택할 때 썸네일이 표시된다.

   

  - 썸네일 스타일

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0006.png" alt="" width="600" style="display: inline-block;"></p>

  - 트리 스타일

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0007.png" alt="" width="600" style="display: inline-block;"></p>

  - settings > Appearance > Thumbnails > 💬ED Thumbnails display mode 에서 스타일을 선택할 수 있음.

    <p align="left">
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0008.png" width="600" style="display: inline-block;">
    </p>

  - 썸네일은 처음에는 이미지가 없다고 보이지 않는데,

    Efficient Loader 💬ED나 LoRA Stacker 💬ED 노드의 위젯 창에서 ℹ️ 클릭

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0046.png" width="500" style="display: inline-block;"></p>

    <code>fetch info from civitai</code>를 클릭 후,

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0017.png" width="500" style="display: inline-block;"></p>

    아랫부분의 - <code>Use as preview</code> 버튼을 눌러주면 저장된다. (직접 모델 파일명.jpg 또는 png로 지정해줄 수 있음)<p></p>

     <p></p>
	 
  - settings > pyssss > ModelInfo > Model Info - Image Preview Max NSFW Level 이 PG 또는 PG13으로 되어 있는 경우, pysssss의 model info를  사용하지 않는다고 간주하고, <code>fetch info from civitai</code>를 클릭시 SHA파일과 TXT파일을 삭제한다.
    

　


- ## 와일드 카드:

  Efficiency Nodes 💬ED는 와일드 카드를 지원함.

   

  - ### 사용법

    - 와일드 카드는 Get booru Tag 💬ED의 `Select to add wildcard`를 눌러 쉽게 와일드 카드를 사용할 수 있음.

      <p align="left">
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0009.png" width="400" style="display: inline-block;">
      </p>

    - 와일드 카드 파일은 임팩트 팩의 와일드 카드를 공유함. `ComfyUI\custom_nodes\comfyui-impact-pack\wildcards`
    - 일반적인 와일드 카드 문법은 모두 사용가능. 로라도 사용가능 하지만, 와일드 카드 안의 와일드 카드는 사용 불가.
    - 로라는 `<lora:File>` 또는 `<lora:File:0.7>` 또는 `<lora:File:0.2:0.4>` 이런식으로 사용하면 된다.
    - 로라의 File은 로라 정보 화면에서 File에 적혀있다.
    - 와일드 카드 인코딩은 Efficient Loader 💬ED에서 처리함. 때문에 와일드카드 사용시 반드시 Get booru Tag 💬ED를 쓸 필요는 없음.
    - 주석 기능 `#` , `//`, `/* */` 를 모두 지원함.

    

  - ### 순차적 와일드 카드

    - Get booru Tag 💬ED의 `text_b` 칸에 다음 처럼 `__와일드카드__#ASC0` 이라고 적으면 된다.

      <p align="left">
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0010.png" width="400" style="display: inline-block;">
      </p>

    - `#ASC숫자`는 와일드카드를 '숫자에서부터' 하나씩 올라가며 순회하고  (와일드 카드 최대 숫자에 도달하면 멈춤)

    - `#DSC숫자`는 와일드카드를 '숫자에서부터' 하나씩 내려오며 순회한다. (0에 도달하면 멈춤)
      (와일드 카드의 갯수를 정확히 모를테니 `#DSC1000` 이렇게 대충 적으면 된다.)

    - `#FIX숫자`는 고정.

    - 순차적 와일드 카드는 Get booru Tag 💬ED로만 가능.

　

- ## 리저널 프롬프트:

  리저널 프롬프트는 영역별로 프롬프트를 달리하고 싶을 때 쓰는 방법이다. ([리저널 워크플로](https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/workflows/workflow_regional.png))

  리저널 프롬프트 사용시 [**A8R8 ComfyUI Nodes**](https://github.com/ramyma/A8R8_ComfyUI_nodes) 노드 설치가 필요.

  

  - ### 리저널 프롬프트 - Text 2 Image

    1. Regional Stacker 💬ED를 오른쪽 클릭, aspect ratio 에서 가로 세로 입력, <code>Create empty image</code>를 누른다. 자동으로 Efficient Loader 💬ED에 가로 세로가 입력되고, Regional Script 💬ED에 연결된 Load Image에 빈 이미지가 들어간다.

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0011.png" width="300" style="display: inline-block;">
       </p>

    2. 다음 처럼 마스크로 영역을 지정한 후, 프롬프트를 작성한다. (로라를 사용하고 싶으면 LoRA Stacker 💬ED를 붙이면 된다)

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0012.jpg" width="800" style="display: inline-block;">
       </p>

    3. 베이스 프롬프트에 다음처럼 적당한 프롬프트를 작성하고 큐 실행

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0013.png" width="700" style="display: inline-block;">
       </p>

    4. 결과물

       <div id="wrap">
           <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0014.png" alt="" width="400" style="display: inline-block;"></div>
           <div class="txt-wrap"><p>(EXIF 있음)</p></div>
       </div>
        
       

  - ### 리저널 프롬프트 - Image 2 Image

    1. [ComfyUI-ImageGallery-ED](https://github.com/NyaamZ/ComfyUI-ImageGallery-ED)가 설치 되어 있다면, 이미지를 더블클릭하면 다음처럼 이미지 갤러리가 열린다.

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0015.png" width="600" style="display: inline-block;">
       </p>

    2. 빨간 부분을 클릭하면 Regional Script 💬ED에 연결된 Load Image에 현재 이미지가 들어간다. 

    3. 마스크로 영역 지정, 프롬프트 작성후, 큐

　

- ## 컨트롤넷:

  컨트롤 넷 사용은 다음처럼 Efficient Loader 💬ED에 Control Net Stacker를 붙여서 사용하면 된다.

  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0016.png" width="800" style="display: inline-block;">
  </p>

  컨트롤넷과 리저널 스크립트를 동시에 사용 가능.

　

- ## Get booru Tag:

  1. 단부루나 갤부루에서 괜찮은 이미지를 발견했다면, 이렇게 주소를 복사해서

     <p align="left">
       <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0018.jpg" width="600" style="display: inline-block;">
     </p>

  2. Get booru Tag 💬ED <code>url</code>에 넣어주면,

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0019.png" width="500" style="display: inline-block;"></p>

  3. 다음 처럼 실시간으로 태그를 추출해준다. (`/* */`는 주석임)

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0020.png" width="500" style="display: inline-block;"></p>
     지원하는 부루 사이트:
  
     - [danbooru](https://danbooru.donmai.us)
  
     - [gelbooru](https://gelbooru.com)
  
     - [aibooru](https://aibooru.online)
  
     - [safebooru](https://safebooru.org)
  
     - [xbooru](https://xbooru.com)
  
     - [yande.re](https://yande.re)
	   
       
  
  
  4. 아래처럼 태그가 너무 많아 정신이 없을때, Get booru Tag 💬ED에서 <code>Group tags by category</code>위젯을 사용할 수 있다.  
  
     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0042.png" width="500" style="display: inline-block;"></p>
  
  5. 클릭하면 카테고리별로 정렬이 된다.
  
     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0043.png" width="500" style="display: inline-block;"></p>
  
  6. `text_a`, `text_c`의 입력은 그것들을 단순히 합쳐 `text`로 출력한다.
  
     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0044.png" width="500" style="display: inline-block;"></p>

　

- ## Set_seed_cfg_sampler:

  KSampler (Efficient) 💬ED, FaceDetailer 💬ED, Ultimate SD Upscale 💬ED 등에는 <code>set_seed_cfg_sampler</code> 위젯이 있다.

  Efficient Loader 💬ED에서 seed, cfg, sampler, scheduler를 한 번만 설정하고 나머지는 일일이 설정하지 않아도 됨.

  - <code>from context</code>는 Efficient Loader 💬ED에서 출력한 <code>context</code>에서 seed, cfg, sampler, scheduler 설정을 가져와서 사용.
  - <code>from node to ctx</code>는 현재 노드의 seed, cfg, sampler, scheduler 설정을 <code>context</code>로 내보낸다.
  - <code>from node only</code>는 현재 노드의 seed, cfg, sampler, scheduler 설정을 이용하고 <code>context</code>에 저장하지는 않음.

  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0023.png" width="400" style="display: inline-block;">
  </p>

　

- ## XY 플롯:

  AI로 그림을 뽑다보면 이런 생각이 들때가 있다. 더 그림을 선명하게 할 수는 없을까? 지금 cfg와 샘플러가 최적인걸까?

  그럴 때 최적의 설정 값을 찾기 유용한 것이 xy플롯이다.

  1. KSampler (Efficient) 💬ED 오른 클릭 > add script > XY plot

     <p align="left">
       <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0024.png" width="500" style="display: inline-block;">
     </p>

  2. XY plot의 <code>ksampler_output_image</code>를 <code>Plot</code>으로 할것!!

     XY plot 오른 클릭 > Add X input > XY Input: Sampler/Scheduler

     XY plot 오른 클릭 > Add Y input > XY Input: Sampler/Scheduler

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0025.png" width="500" style="display: inline-block;"></p>

  3. 큐를 돌리면 다음처럼 한눈에 적절한 설정 값을 확인할 수 있다.

     <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0026.jpg" width="700" style="display: inline-block;"></p>

　

- ## Refiner script:

  리파이너 스크립트는 KSampler (Advanced)를 차용한 노드이다.

  

  - ### 용도

    1. Hires FIx

       (Ultimate SD Upscale 💬ED로 Hires FIx하면 느리기도 하거니와 배꼽이 두 개가 되는 것 처럼 이미지가 변형될 경우가 있다. 
         그럴때 Refiner script로 Hires FIx하면 훨씬 낫다.)

    2. 다른 모델로 리파이닝하기 (색감, 텍스쳐 같은걸 변경시킬 수 있다.)

    

  - ### Refiner script로 Hires FIx 하는법

    1. Load Image 💬ED의 <code>upscale_method</code>와 <code>keep_proportions</code>를 이용해 2배로 업스케일.

       (<code>keep_proportions</code>를 2x로 설정하면 <code>width, height</code>를 일일히 입력하지 않아도 자동으로 맞춰준다.)

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0035.png" width="400" style="display: inline-block;">
       </p>

    2. KSampler (Efficient) 💬ED 오른클릭 > Add script > Refiner Script 💬ED 추가하고, <code>steps, denoise, start_at_step</code>을 설정한다.

       (Hires FIx 할 때 <code>start_at_step</code>은 <code>step</code>의 절반 정도가 적당한 듯. 직접 최적의 <code>denoise, start_at_step</code> 값을 찾아야함)

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0036.png" width="600" style="display: inline-block;">
       </p>

    3. Refiner Script 💬ED에  LoRA Stacker 💬ED를 붙일 수 있다. 

       (리파이닝을 할 때 추가적으로 쓰는 로라이다(다른 모델을 로딩했을 경우에는 이 로라만 사용함). 예를 들어 Hires Fix 할 때 인물이 뒤틀리거나 비율이 이상해지면, [이 로라](https://civitai.com/models/1461427)를 사용하면 결과가 좋아질 수 있다.)

       <p align="left">
         <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0045.png" width="600" style="display: inline-block;">
       </p>

    4. 큐를 돌린다.

       <div id="wrap">
           <div class="img-wrap"><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0037.png" alt="" width="400" style="display: inline-block;"></div>
           <div class="txt-wrap"><p>(EXIF 있음)</p></div>
       </div>

　



- ## 💬ED 노드 설명:

  <details>
      <summary><b>Efficient Loader 💬ED</b></summary>
  <ul>
          <p></p>
      <li>대략 Load Checkpoint, CLIP Set Last Layer, Empty Latent Image, Repeat Latent Batch 등을 하나로 묶은 것.<br><i>(단순히 네 가지를 합친 것보다 훨씬 더 다양한 기능을 가지고 있다.)</i><br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0021.png" width="250" style="display: inline-block;">
        </li>
      <p></p>
      <li>위의 노드 묶음과 달리 클릭 한번으로 <code>Txt2Img</code>, <code>Img2Img</code>, <code>Inpaint</code> 모드 설정이 가능하다.<br><i>(<code>Txt2Img</code>로 설정시 연결된 Ksampler (Efficient) 💬ED의 <code>denoise</code> 값이 자동으로 1로 설정됨.)</i><br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0047.png" width="250" style="display: inline-block;">
        </li>
      <p></p>
      <li><code>Inpaint(MaskDetailer)</code> 모드<br><i>(그냥 Inpaint를 사용하면 점점 화질이 열화되는데 Impact Pack의 MaskDetailer를 차용해 보다 나은 이미지 품질이 가능함.</i><br>
        <i>자세한 것은 <code>Inpaint(MaskDetailer)</code>에서 설명.)</i><br>
        <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0048.png" width="250" style="display: inline-block;">
        </li>
      <li>seed, cfg, sampler, scheduler를 설정하고 <code>context</code>에 저장. 후에 Ksampler (Efficient) 💬ED등에서 그 설정값을 이용할 수 있다.</li>
      <li>체크 포인트의 ℹ️ 클릭하면 모델의 정보를 볼 수 있다. (처음에는 <code>fetch info from civitai</code> 실행.)
        <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0053.png" width="250" style="display: inline-block;"><br>
          <i>(<code>fetch info from civitai</code>를 실행하면 크기가 큰 모델은 해쉬값을 찾느라 '첫' 로딩이 느리다. 처음 한번은 "<code>Use as preview</code>"를 눌러 주는걸 권장.)</i><br></p>
      </li>
      <p></p>
      <li>오른 클릭의 드롭다운 메뉴<br>
          <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0049.png" width="150" style="display: inline-block;">
          <p> <code>📐 Aspect Ratio...</code>는 <code>image_width</code>와 <code>image_height</code>에 선택한 값을 입력한다.<br>
            <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/f92fdd33-ddcb-4b42-904c-4c67a52e4aa0" width="250" style="display: inline-block;"><br>
            <i>(<code>Txt2Img</code> 모드로 이미지를 만들 때 편리하다. ◆ 표시는 추천 해상도)</i><br></p>
      </li>
      <p></p>
      <li>Tiled VAE 인코딩<br>
          <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/b160f24f-09f6-460f-a1a4-e906077ff61b" width="300" style="display: inline-block;"><br>
            - 오른 클릭 > Property Panel에서 <code>Use tiled VAE encode</code>를 true로 하면 VAE 인코딩시에 Tiled VAE 인코딩을 사용한다.<br>
            - Tiled VAE 인코딩은 큰 이미지를 VRAM이 부족해도 인코딩할 수 있다. 대신 기본보다 느리다.<br>
      </li>
      <p></p>
      <li>로라, 임베딩, 컨트롤 넷 스태커를 <code>lora_stack</code>과 <code>cnet_stack</code>에 연결 가능.</li>
      <p></p>
      <li>Property Panel에서 <code>Token normalization</code>과 <code>Weight interpretation</code>으로 프롬프트 <a href="https://github.com/BlenderNeko/ComfyUI_ADV_CLIP_emb">인코딩</a> 방식 설정 가능.</li>
      <p></p>
      <li>Property Panel에서 <code>Use Latent Rebatch</code>로 배치 타입 설정 가능. true(기본값)로 설정하면 배치를 한 번에 처리하는 것이 아니라 나눠서 처리한다.</li>
      <p></p>
      <li><code>Clip skip</code>은 0으로 설정하면 <code>Clip skip</code>을 건너뜀.</li>
      <p></p>
  </ul>
  </details>
  <details>
      <summary><b>KSampler (Efficient) 💬ED</b></summary>
  <ul>
          <p></p>
  - 원래 에피션트 노드에 <code>context</code>를 입력 받을 수 있게 수정한 노드.<p></p>
  - 이미지를 샘플링 후 이미지를 <code>CONTEXT</code>와 <code>OUTPUT_IMAGE</code>에 출력, <code>steps</code>는 <code>STEPS_INT</code>에 출력한다.<p></p>
  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0022.png" width="500">
  </p>
      <p></p>   
      <p></p>
      <li>VAE decode 설정<br>
        - Properties Panel에서 <code>Use tiled VAE decode</code>를 true로 하면 된다.<br>
      </li>
  </ul>
  </details>
  <details>
      <summary><b>Inpaint(MaskDetailer) 모드</b></summary>
  <ul>
  <p></p>
  - Efficient Loader 💬ED에서 Inpaint(MaskDetailer) 모드를 선택하면 에피션트 샘플러 💬ED가 마스크 디테일러 모드로 변경된다.<p></p>
  - Impact Pack의 MaskDetailer를 그대로 통합시킴.<p></p>
  - 인페인트하면서 화질의 열화가 일어나지 않는다. 이미지 퀄리티가 더 낫다.<br>
    (사용법은 기존의 MaskDetailer와 동일하다. 디테일러의 사용법은 <a href="https://arca.live/b/aiart/126870050">여기를</a> 참조)
  <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/09e4dfd2-e1f7-4118-8bb2-2adcdca236d0" width="400">
  </p>
  - 마스크 디테일러의 <code>drop size, cycle, inpaint model, noise mask feather</code>는 Property Panel에서 설정 할 수 있음<p></p>
  </ul>
  </details>
  <details>
      <summary><b>Load Image 💬ED</b></summary>
  <ul>
  <p></p>
  <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0026.png" width="400">
  </p>
  - 이미지 로딩과 업스케일을 합친 노드. 프롬프트 텍스트도 출력된다.<p></p>
  <li>이미지 업스케일은 <code>upscale_method</code>에서 업스케일 방식을 선택, <code>width</code>와 <code>height</code>를 입력하면 된다.<br>
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0027.png" width="400"><br>
  </li>
  <li><code>keep_proportions</code>으로 이미지의 비율을 유지한 채 업스케일을 할 수 있다.</li>
  <li>1.5x, 2x, 3x등은 <code>width, height</code>의 값을 무시하며 비율에 맞게 가로, 세로를 자동으로 조절한다.</li>
  <li><code>based on width</code>는 <code>width</code>에 입력받은 크기를 유지한 채로 비율에 맞게 세로를 자동으로 조절한다.</li>
  <p></p>
  - 큐를 돌리면 아래처럼 프롬프트, seed가 표시된다. <br>
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/5b18adb0-5e8e-4cc0-963d-287cb5d19e38" width="700"><br>
    (설치된 노드의 프롬프트만 추출할 수 있으며, 설치되지 않은 노드는 추출하지 못한다.)<br>
  </ul>
  </details>
  <details>
      <summary><b>Save Image 🔔ED</b></summary>
  <ul>
  <p></p>
  <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/8e730793-1c61-4152-90a7-343de68d16a6" width="300">
  </p>
  - Save Image에 <code>context</code>입력을 추가하고 이미지를 입력 받으면 종소리가 들리게 수정한 노드.<p></p>
  <li>Properties Panel에서 <code>Play sound, Sound Volume</code>으로 종소리를 끄고 켜거나 음량을 조절할 수 있다. (음량 범위:0 ~ 1; <b><code>Play sound</code>는 기본 꺼짐</b>, 제목 <code>🔕ED</code>=꺼짐 / <code>🔔ED</code>=켜짐; 구버전 워크플로는 처음 불러올 때 기존 기본값(켜짐)을 꺼짐으로 마이그레이션하며 이후 수동으로 켠 값은 유지)<br>
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/946fcc7f-6a06-4377-bfde-4516d616bd55" width="500"><br>
  </li>
  <p></p>
  <li>종소리를 바꾸고 싶으면 <code>efficiency-nodes-comfyui\js\assets\notify.mp3</code> 를 변경하면 된다.</li>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Stacker 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0051.png" width="300">
    </p>
    - 최대 9개까지의 로라를 한번에 로딩할 수있는 노드이다.<p></p>
    <p></p>
    <li>Efficient Loader 💬ED와 마찬가지로 이름 입력 창은 하위 폴더별로 서브메뉴가 만들어지며 로라의 프리뷰 이미지 표시<br>
      <img src="https://github.com/user-attachments/assets/2e98c870-1d8f-407d-83da-953c6ab13e87" width="300"><br>
      <i>폴더와 로라가 함께 있을땐 유형 별로 정렬이 안되는데 그땐 폴더 이름 맨 앞에 <code>-</code>를 붙여주면 정렬이 된다.)</i><br>
    </li>
    <p></p>
    <li>토글 버튼을 클릭해서 개별 로라를 끄거나 켤 수 있다.<br>
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0054.png" width="300"><br>
    </li>
    <p></p>
    <li>로라 선택 창의 ℹ️를 클릭해 아래처럼 편리하게 트리거 워드(Trained words)를 찾을 수 있다.<br>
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
    - 임베딩 일일이 치는거 스펠링도 기억안나고 짜증나서 하나 만들었다.<br><br>
    <p></p>
    <li>기능은 단순하게 Efficient Loader 💬ED의 positive, negative 프롬프트 마지막에 임베딩 문자열을 추가해준다.</li>
    <p></p>
    <li> Efficient Loader 💬ED만 작동함.</li>
    <p></p>
    <li>로라 스태커와 동일하게 선택 창의 ℹ️를 클릭해 정보를 볼 수 있다.</li>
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
    - Efficient Loader 💬ED의 <code>Use Latent Rebatch</code>가 true일때 와일드 카드를 처리하는 노드.<br>
    <i>(배치 별로 와일드 카드를 따로 적용하게 하기 위해서 만들었음)</i><br>
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0029.png" width="600">
    <p></p>
    <li>Context노드와 비슷하게 생겻듯이 동일한 기능을 함.</li>
    <p></p>
    <li>Properties Panel에서 <code>Turn on Apply Lora</code>를 true로 하면, 로라 적용을 시점을 늦출 수 있음.<br>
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
    - TIPO노드에 <code>context</code>를 입력받을 수 있게 수정한 버전.<p></p>
    - 프롬프트를 랜덤하게 뽑아주는 노드이다. 자세한 것은 <a href="https://github.com/KohakuBlueleaf/z-tipo-extension">여기를</a> 참조<p></p>
    - 사용을 위해선 z-tipo-extension 설치가 필요하다.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Regional Stacker 💬ED, Regional Script 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0038.png" width="500">
    </p>
    - 리저널 프롬프트에 사용하는 노드.<p></p>
    - Regional Script 💬ED의 <code>url</code>은 Get booru Tag 💬ED <code>url</code>과 같은 기능을 한다. 갤부루나 단부루의 태그를 가져올 수 있음.<p></p>
    - Regional Script 💬ED의 프롬프트 창은 와일드 카드 입력 가능.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Refiner Script 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0039.png" width="300">
    </p>
    - KSampler (Efficient) 💬ED노드에 리파이닝 작업을 추가해주는 노드.<p></p>
    - Load Checkpoint를 붙여 다음처럼 다른 모델로 리파이닝 할 수 있다.<br><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0040.png" width="500"><p></p>
    - <code>ignore_batch_size</code> true는 배치 사이즈를 무시하고 한 번만 작업.<p></p>
    - <code>do_refine_only</code> true는 리파이닝만. false는 이미지를 샘플링 한후 리파이닝.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Int Holder 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0033.png" width="400">
    </p>
    - KSampler (Efficient) 💬ED로 이미지를 만들면 <code>steps</code>을 기억하고 있다가 Hires Fix 실행 시에 <code>context</code>에 저장하는 노드, <p></p>
    - FaceDetailer 💬ED, Ultimate SD Upscale 💬ED는 <code>context</code>에 <code>steps</code>가 들어 있다면 그걸 우선 꺼내서 사용함.<p></p>
    - <code>steps</code>를 일일이 다시 입력하기 귀찮아서 만든 노드.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>FaceDetailer 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/3c79367f-e2f7-4f3c-bffe-48be9a6627c9" width="250">
    </p>
    - Impact pack의 FaceDetailer 애드온.<p></p>
    - <code>context</code>를 입력받을 수 있게 수정한 버전.<p></p>
    - KSampler (Efficient) 💬ED와 마찬가지로 <code>set_seed_cfg_sampler</code> 설정이 있으며, 각종 모델 로더를 통합한 노드.<p></p>
    - 디테일러의 사용법은 <a href="https://arca.live/b/aiart/126870050">여기를</a> 참조<p></p>
    <li>아래처럼 <code>wildcard</code>에 프롬프트 텍스트를 입력할 수 있다.<br>
      <img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0031.png" width="400"><br>
      <i>(FaceDetailer 💬ED에서 눈을 더 반짝이게 하고 싶다던가 표정을 바꾸고 싶을 때 유용하다.</i><br>
      <i>디테일러 프롬프트에 대한 것은 <a href="https://arca.live/b/aiart/126917339">여기를</a> 참조)</i><br>
    </li>
  </ul>
  </details>
  <details>
    <summary><b>MaskDetailer 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/87bbd155-8b06-423d-b8e8-04a8f55b223d" width="250">
    </p>
    - Impact pack의 MaskDetailer 애드온.<p></p>
    - <code>context</code>를 입력받을 수 있게 수정한 버전.<p></p>
    - KSampler (Efficient) 💬ED와 마찬가지로 <code>set_seed_cfg_sampler</code> 설정이 있음.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Detailer (SEGS) 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/c538b972-0e14-4b53-861d-ed0f78da0248" width="250">
    </p>
    - Impact pack의 Detailer (SEGS) 애드온.<p></p>
    - <code>context</code>를 입력받을 수 있게 수정한 버전.<p></p>
    - KSampler (Efficient) 💬ED와 마찬가지로 <code>set_seed_cfg_sampler</code> 설정이 있음.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Ultimate SD Upscale 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/jags111/efficiency-nodes-comfyui/assets/43065065/34fc20e4-8577-4716-9197-f63a31a6a31f" width="200">
    </p>
    - Ultimate SD Upscale의 애드온.<p></p>
    - <code>context</code>를 입력받을 수 있게 수정한 버전.<p></p>
    - KSampler (Efficient) 💬ED와 마찬가지로 <code>set_seed_cfg_sampler</code> 설정이 있으며, upscale 모델 로더를 통합한 노드.
  </ul>
  </details>
  <details>
    <summary><b>SUPIR 💬ED</b></summary>
  <ul>
    <p></p>
    <p align="left">
    <img src="https://github.com/user-attachments/assets/ef20c2cf-e0fa-4505-a432-50a97d0cb7f4" width="400">
    </p>
    - ComfyUI-SUPIR의 애드온. SUPIR는 High-res Fix에 탁월한 성능을 보여주지만 6개나 되는 노드가 필요한데, 그것을 단 두 개로 줄였다.<p></p>
    - SUPIR는 전용 모델이 필요하다. 모델 다운 및 자세한 것은 <a href="https://github.com/kijai/ComfyUI-SUPIR">여기를</a> 참조<p></p>
    - KSampler (Efficient) 💬ED와 마찬가지로 <code>set_seed_cfg_sampler</code> 설정이 있으며, 로더는 upscale + SUPIR 모델 로더와 업스케일러가 통합되어 있음.<p></p>
    - 업스케일은 업스케일 모델로 업스케일 하고 나서 원하는 크기에 맞춰 다운 스케일하고 upscaled image에 출력한다.<p></p>
    - <a href="https://github.com/kijai/ComfyUI-SUPIR">ComfyUI-SUPIR</a>  설치 필요.<p></p>
    - 예시 동영상<p></p>
  <video  src="https://github.com/kijai/ComfyUI-SUPIR/assets/40791699/5cae2a24-d425-462c-b89d-df7dcf01595c"  controls>예시 동영상  </video>
  </ul>
  </details>
  <details>
    <summary><b>Power Lora Loader 💬ED (LORA_STACK)</b></summary>
  <ul>
    <p></p>
    - 활성화 토글, 분리된 Model / CLIP 강도와 미리보기를 갖춘 확장 LoRA 스택 로더. <code>CONTEXT</code>, <code>LORA_PIPE</code>, <code>MODEL</code>, <code>CLIP</code>, <code>LORA_STACK</code>을 출력하며, 하위 ED XY 및 Normalizer 노드는 <code>LORA_PIPE</code>에서 불변 스택을 읽습니다.<p></p>
    - <a href="POWER_LORA_LOADER_ED.md">POWER_LORA_LOADER_ED.md</a> 참고.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Weight Normalizer 💬ED</b></summary>
  <ul>
    <p></p>
    - <code>Power Lora Loader ED.LORA_PIPE</code>에서 활성화된 LoRA 스택을 자동으로 읽어 재매핑된 <code>MODEL</code>, 상세한 <code>INFO</code> 보고서, 그리고 최종 유효 강도와 잠금 메타데이터를 담은 <code>LORA_PIPE</code>를 출력합니다(선형 <code>LoRA Random Selector 💬ED</code> 체인 또는 <code>Context Big.lora_pipe</code>로 연결). LoRA 행을 중복 입력하지 않고 Star LoRA Weight Normalizer의 <code>normalize</code> / <code>blend</code> 동작을 재현합니다.<p></p>
    - 파라미터: <code>mode</code> (<code>normalize</code> / <code>blend</code>), <code>min_strength_map</code> (0 = 꺼짐; &gt;0이면 포함된 최소 강도를 비례하여 그 값으로 매핑하며 <code>target_weight</code>보다 우선; 바 노란색 강조), <code>target_weight</code>, <code>rounding_normalize</code>와 <code>rounding_exclude</code> (꺼짐 / 소수 1자리 / 소수 2자리, 독립 설정), 그리고 <code>exclude_count</code>와 동적 제외 행(<code>exclude_lora_N</code> 토글 바 + <code>exclude_lora_N_strength</code> 배율, 기본 <code>1.00</code>).<p></p>
    - 제외 행은 정규화 합계에서 빠지며 <code>Power Loader 강도 × 행 배율</code>로 적용됩니다(예: <code>0.80 × 0.50 = 0.40</code>). <code>LORA_PIPE</code>는 normalize 모드에서 모든 행의 최종 강도(포함 행=정규화/매핑/반올림; 제외 행=배율 적용)를, blend 모드에서는 고정 제외 행만 담고, <code>ed_locks</code>를 함께 실어 다운스트림 Selector가 제외 행을 무작위화하거나 배율을 중복 적용하지 않도록 합니다. XY Sweep/Plot에서는 <code>apply_normalizer</code> 스위치를 켜면 모든 셀에 이 규칙이 적용됩니다.<p></p>
    - <a href="LORA_WEIGHT_NORMALIZER_ED.md">LORA_WEIGHT_NORMALIZER_ED.md</a>와 번들된 <a href="workflows/ED_LoRA_Normalizer_XY_Sweep_SingleX_Demo.json">단일 X축</a> / <a href="workflows/ED_LoRA_Normalizer_XY_Grid_nXn_Demo.json">n×n 그리드</a> 데모 JSON 참고.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>LoRA Random Selector 💬ED</b></summary>
  <ul>
    <p></p>
    - 권장 선형 배선: <code>Power Lora Loader ED → LoRA Weight Normalizer ED → LoRA Random Selector ED</code> (또는 <code>Power Lora Loader ED.LORA_PIPE → Selector.lora_pipe</code> 직접 연결). 업스트림 <code>ED_LORA_PIPE</code>에서 <code>lora_count</code>개의 LoRA를 무작위 선택해 <code>Model{i}S~Model{i}E</code> 범위에서 모델 강도를 덮어씁니다(정수 / 소수 1 / 2 / 3자리). 업스트림 Normalizer의 <code>ed_locks</code>를 읽어 <code>use_normalizer_excludes=true</code>이면 제외 행은 선택 대상에서 빠지고 Normalizer 적용 강도로 고정되며, 나머지는 파이프 기준값을 유지합니다. <code>apply_normalizer</code>(기본 <code>false</code>, <b>true이면 노란색 바</b>)는 <code>XY Input: LoRA Sweep / Plot</code>과 같은 의미로, true일 때 업스트림 Normalizer 잠금 메타데이터의 정규화 전 원래 강도(<code>source_strengths</code>)로 “미선택 행=원래 강도, 선택 행=무작위 강도, 제외 행=잠금 강도” 스택을 재구성한 뒤 워크플로 Normalizer(<code>min_strength_map</code> / <code>target_weight</code> / 반올림; 잠금 제외 행은 배율을 중복 적용하지 않음)로 한 번만 매핑하므로 선형 체인에서도 무작위 강도가 실제로 매핑됩니다(예: 원본 0.2~1.0, <code>min_strength_map=0.05</code>일 때 무작위 1.0 → 0.25). <code>Power Loader → Selector</code>만으로도 정규화할 수 있습니다. <code>remove_unselected_loras=true</code>이면 선택 행 + 고정 제외 행만 유지합니다.<p></p>
    - 출력: <code>MODEL</code>, <code>LORA_PIPE</code>(최종 유효 스택 + 잠금 정보 전달), <code>INFO</code>, <code>SEED</code>(이번 실행 실제 seed, STRING), <code>SELECTED</code>(선택된 LoRA와 강도, <code>name: strength</code>; <code>apply_normalizer=true</code> normalize 모드에서는 최종 적용 강도); <code>SCRIPT</code> 아님. <code>random_seed=0</code>은 실행마다 새로 무작위, 구 그래프(Selector → Normalizer / 병렬)는 prompt 폴백으로 계속 인식.<p></p>
    - 이미지 메타데이터: <code>SEED</code> / <code>SELECTED</code> / <code>LORA_PIPE</code> / <code>INFO</code>를 <code>Save Image 🔔ED</code>에 연결하고 <code>Load Image with LoRA Info 💬ED</code> 또는 <code>Load Image 💬ED</code>로 읽습니다. <a href="LORA_RANDOM_SELECTOR_ED.md">LORA_RANDOM_SELECTOR_ED.md</a>, <a href="IMAGE_LORA_METADATA_ED.md">IMAGE_LORA_METADATA_ED.md</a> 참고.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>Load Image with LoRA Info 💬ED / Save Image 🔔ED 메타데이터</b></summary>
  <ul>
    <p></p>
    - <code>Load Image with LoRA Info 💬ED</code>는 <code>image</code> 입력 하나만 가진 독립 이미지 열기/업로드 노드입니다. 출력: <code>IMAGE</code>, <code>MASK</code>, <code>INFO</code>, <code>SEED</code>(INT), <code>SELECTED_LORAS</code>, <code>ALL_LORAS</code>. 먼저 <code>ed_seed</code> / <code>ed_selected_loras</code> / <code>ed_all_loras</code> / <code>ed_lora_info</code>를 읽고, 없으면 A1111 <code>parameters</code>의 Seed / <code>&lt;lora:...&gt;</code>, Selector INFO의 <code>Selected (...)</code> 구간, 내장 API prompt의 관련 Power Loader / LoraLoader 행(소스 강도만)으로 폴백합니다. <code>Load Image 💬ED</code>도 기존 3개 출력 뒤에 같은 <code>SEED</code> / <code>SELECTED_LORAS</code> / <code>ALL_LORAS</code> / <code>INFO</code>를 추가로 제공합니다.<p></p>
    - <code>Save Image 🔔ED</code>: <code>output_folder</code>와 <code>filename_prefix</code>가 분리됩니다(<code>filename_prefix</code>에 디렉터리가 있던 구버전은 <code>output_folder</code>가 비어 있을 때 자동 분할 호환; <code>%date:...%</code> 토큰 지원). <code>IMAGE</code> 출력이 추가되어 저장한 이미지 배치를 다운스트림 노드(미리보기 / 후처리 / 재저장)로 그대로 전달합니다. 선택 메타데이터 입력: <code>used_seed</code>, <code>lora_pipe</code>, <code>selected_loras</code>, <code>info</code>, 덮어쓰기용 <code>positive_prompt</code> / <code>negative_prompt</code> / <code>model_name</code>.<p></p>
    - Civitai 자동 인식: 실행 prompt 그래프에서 프롬프트, Steps, CFG, Sampler/Scheduler, Seed, 모델, LoRA 행을 추출해 A1111 <code>parameters</code>(<code>Model hash</code>, <code>Lora hashes</code>, <code>Hashes</code>; AutoV2 = SHA-256 앞 12자리 16진수, <code>.ed_civitai_hash_cache.json</code> 캐시)를 작성합니다. PNG를 Civitai Gallery → Add Post에 끌어다 놓으면 프롬프트/설정/LoRA·모델 링크가 자동으로 채워집니다. <a href="IMAGE_LORA_METADATA_ED.md">IMAGE_LORA_METADATA_ED.md</a> 참고.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>XY Input: LoRA Sweep 💬ED / XY Input: LoRA Plot</b></summary>
  <ul>
    <p></p>
    - <code>XY Input: LoRA Sweep 💬ED</code>: <code>Power Lora Loader ED.LORA_PIPE</code>에서 가져오는 불변 스택 기반 LoRA 스윕. <code>batch_count</code>(셀 수), <code>axis</code>(<code>X Model</code>, <code>X Clip</code>, <code>Y Model</code>, <code>Y Clip</code>, <code>X Model and Clip</code>, <code>Y Model and Clip</code>), Model/Clip Start–End 범위가 있는 동적 스캔 행, <code>apply_normalizer</code> 불리언 스위치(기본 <code>false</code>; true이면 노란색으로 강조되고 셀별로 Normalizer 매핑 적용)를 지원합니다.<p></p>
    - <code>XY Input: LoRA Plot</code>: 동일한 <code>apply_normalizer</code> 스위치가 있는 레거시 스택 후 오버레이 컴포저; 활성화하면 이미 적용된 모델 위에 복사본을 다시 쌓지 않고 원본 기본 모델 + 전체 스택으로 셀을 재구성하여 Normalizer 매핑을 실행합니다.<p></p>
    - 단일 X축 배치는 Sweep 노드 하나를 <code>XY Plot.X</code>에 연결하고, n×n 그리드는 Sweep 노드 두 개(X와 Y)를 <code>XY Plot.X/Y</code>에 연결합니다; <code>XY Plot.SCRIPT</code>를 <code>KSampler (Efficient) 💬ED.script</code>에 연결하세요. <a href="XY_LORA_SWEEP_ED.md">XY_LORA_SWEEP_ED.md</a>와 <a href="XY_LORA_PLOT_ED.md">XY_LORA_PLOT_ED.md</a> 참고.<p></p>
  </ul>
  </details>
  <details>
    <summary><b>XY Plot (ED)</b></summary>
  <ul>
    <p></p>
    - ED 자체 XY 스크립트 컴포저: <code>X</code> / <code>Y</code> 축을 <code>grid_spacing</code>, <code>XY_flip</code>, <code>Y_label_orientation</code>, <code>cache_models</code>, <code>ksampler_output_image</code>(<code>Images</code> / <code>Plot</code> / <code>Plot+Image</code>)와 결합합니다. <code>KSampler (Efficient) 💬ED</code>용 <code>SCRIPT</code>를 출력합니다.<p></p>
    - 연결된 Sweep/Plot 축에 <code>apply_normalizer=true</code>가 설정되면 <code>KSampler (Efficient) 💬ED</code>가 셀별 노멀라이저 계획(<code>[XY-ED-NORM] ... effective stack</code>)을 출력하고 <code>XY_PLOT_IMAGE</code>를 통해 라벨이 붙은 그리드를 반환합니다.<p></p>
  </ul>
  </details>

　

## **설치:**
1. 매니저 > 커스텀 노드 매니저 > 검색에서 다음을 설치:

   [**ComfyUI Impact Pack**](https://github.com/ltdrdata/ComfyUI-Impact-Pack)  (선택)

   [**ComfyUI Impact Subpack**](https://github.com/ltdrdata/ComfyUI-Impact-Subpack)  (선택)

   [**ComfyUI-Custom-Scripts**](https://github.com/pythongosssss/ComfyUI-Custom-Scripts)  (선택)

   [**ComfyUI_UltimateSDUpscale**](https://github.com/ssitu/ComfyUI_UltimateSDUpscale)  (선택)

   [**rgthree-comfy**](https://github.com/rgthree/rgthree-comfy)  (호환 어댑터 전용, 선택)

   [**efficiency-nodes-comfyui**](https://github.com/jags111/efficiency-nodes-comfyui)  (구버전 워크플로 호환 전용, 선택)

   [**efficiency-nodes-ED**](https://github.com/NyaamZ/efficiency-nodes-ED)  (본체)

   [**ComfyUI-ImageGallery-ED**](https://github.com/NyaamZ/ComfyUI-ImageGallery-ED)  (같이 쓰면 편리)

   [**ComfyUI_BiRefNet_ll**](https://github.com/lldacing/ComfyUI_BiRefNet_ll)  (선택)

   [**z-tipo-extension**](https://github.com/KohakuBlueleaf/z-tipo-extension)  (선택)

   [**A8R8 ComfyUI Nodes**](https://github.com/ramyma/A8R8_ComfyUI_nodes)  (선택)


2. 설치 후 > 리스타트 >
   <code>ComfyUI\custom_nodes\efficiency-nodes-ED\start.bat</code> 실행

3. 설치 자체 점검(선택): `install.py`는 플러그인 필수 파일(코어 노드, LoRA 노드, 프론트엔드 `js` 등)을 확인하며 다른 커스텀 노드 패키지에 의존하지 않습니다. 테스트는 `tests/`에 있으며 플러그인 폴더에서
   `python -m unittest discover -s tests -t . -p "test_*.py"`로 실행할 수 있습니다.

　

## ***에러 발생시 해결법***

- FaceDetailer 💬ED, Ultimate SD Upscale 💬ED의 steps가 멋대로 고정되는 문제는 이 노드(Int Holder 💬ED) 때문임.

    <p><img src="https://raw.githubusercontent.com/NyaamZ/efficiency-nodes-ED/refs/heads/main/html_resource/0034.png" width="250" style="display: inline-block;"></p>
    
    Sampler (Efficient) 💬ED로 이미지를 만들면 <code>steps</code>를 기억하고 있다가 Hires Fix 실행 시에 <code>context</code>에 저장하는 노드인데,
    
    (FaceDetailer 💬ED, Ultimate SD Upscale 💬ED는 <code>context</code>에 <code>steps</code>가 들어 있다면 그걸 우선 꺼내서 사용함. <code>steps</code>를 일일이 다시 입력하기 귀찮아서 만든 노드),
    
    불필요하거나 직접 <code>steps</code>를 입력하려면, 이 노드를 뮤트(Ctrl+M)하거나 또는 삭제하고, Ctx 노드의 <code>steps</code>와 KsamplerED의 <code>steps_int</code>의 연결을 끊으면 됨


　

## 라이선스

이 프로젝트는 원본 [efficiency-nodes-comfyui](https://github.com/jags111/efficiency-nodes-comfyui)(jags111)와 동일한 **GNU General Public License v3.0**( [`LICENSE`](LICENSE) 참조)으로 배포됩니다.

위에 언급된 선택적 동반 플러그인(예: Impact Pack, rgthree-comfy, StarNodes, ComfyUI-Custom-Scripts, z-tipo-extension, ComfyUI-SUPIR)은 이 저장소에 **함께 포함되지 않으며** 각자의 라이선스를 유지합니다. 선택적 `SUPIR 💬ED` 어댑터는 별도로 설치한 ComfyUI-SUPIR를 호출할 뿐이며, ComfyUI-SUPIR는 비상업적 라이선스로 배포되므로 사용 전에 해당 조건을 확인하세요.

　

## 알려진 버그
...
