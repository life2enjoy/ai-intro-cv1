# ImageNet 사전학습 모델은 AI 생성 이미지에서 무엇을 보는가

**What Do ImageNet-Pretrained Models See in AI-Generated Images?**

연세대학교 인공지능개론(CAS2250) 팀 프로젝트 · 5조 · 2026년 2학기

> ImageNet으로 사전학습한 분류 모델(Backbone 고정 + 선형 분류기)만으로 실제 사진과 AI 생성 이미지를 **AUROC 0.980~0.997**로 구분할 수 있음을 보였습니다. 이어서 네 가지 통제 실험으로 이 성능이 **ImageNet 사전학습**에서 나오며, 모델이 동물의 **모양이 아니라 이미지 전체에 퍼진 약 8~32px 크기의 국소 질감**을 단서로 쓴다는 것을 확인했습니다.

<p align="center"><img src="docs/figures/fig1_pairs.jpg" width="760" alt="실사 사진과, 같은 캡션으로 만든 SD v1.4·SDXL·FLUX 이미지 쌍"></p>
<p align="center"><sub>실사 1장과, 그 실사를 설명한 같은 캡션으로 생성 AI 3종이 만든 이미지(모델 입력과 같은 224×224 crop)</sub></p>

📄 **[최종 보고서 (PDF)](docs/report.pdf)** · 📊 **[발표 자료 (PDF)](docs/slides.pdf)**

---

## 핵심 결과

| 질문 | 실험 | 결과 |
|---|---|---|
| 구분할 수 있는가? | 9개 Backbone linear probing | ImageNet 모델 6종 모두 **AUROC 0.980~0.997**, 탐지 전용 DRCT(0.999)와 비슷 |
| 왜 되는가? | 같은 구조를 무작위 가중치로 고정 | AUROC **0.65~0.83**으로 하락 → 성능은 구조보다 **ImageNet 사전학습**에서 옴 |
| 무엇을 보는가? | 패치 섞기, 가우시안 블러 | 32px로 섞어도 탐지 유지율 **0.92**(동물 분류 0.54), 8px에서 0.17 → **약 8~32px 국소 질감** |
| 어디를 보는가? | Occlusion 맵, 섞기 전후 비교 | 중요 영역이 동물에 몰리지 않고 **이미지 전체에 분산** |

## 배경과 연구 질문

1차 과제에서는 ImageNet 사전학습 Backbone 6종(ResNet-18/50, EfficientNet-B0, ConvNeXt-T, ViT-B/16, Swin-T)에 선형 분류기만 붙여 동물 8종을 분류했고, 모두 test 정확도 96~99%를 기록했습니다.

2차 과제에서는 같은 특징으로 **실제 사진과 AI가 만든 사진도 구분할 수 있는지** 물었습니다. AI 이미지 탐지에는 보통 탐지 전용 모델이나 CLIP 같은 멀티모달 모델을 씁니다. 일반 ImageNet 분류 특징만으로도 충분하다면 탐지에 필요한 정보가 일반적인 이미지 특징 안에 이미 들어 있다는 뜻이 됩니다. 성능을 확인한 뒤에는 모델이 쓸 수 있는 세 가지 단서 후보(① 전체 모양, ② 수십 px 크기의 국소 질감, ③ 픽셀 수준의 고주파 흔적)를 하나씩 없애 보며 무엇에 기대는지 확인했습니다.

## 데이터셋

| 항목 | 내용 |
|---|---|
| 실사 | iNaturalist 동물 사진, 동물 8종(개, 고양이, 사슴, 여우, 곰, 토끼, 다람쥐, 늑대) |
| 생성 AI | Stable Diffusion v1.4, SDXL 1.0 Base, FLUX.1-schnell |
| 캡션 | 실사 1장마다 `a photo of a {색} {동물}, {자세}, {시점}, {구도}, {실내/실외}, {배경} in the background` 형식으로 작성해 세 모델에 공통 입력 |
| 규모 | **742쌍, 2,968장**(출처별 742장). 품질 미달 시 최대 5회 재생성, 끝까지 실패한 30쌍은 네 출처 모두에서 제외 |
| 형식 통일 | AI 이미지를 같은 쌍의 실사와 같은 해상도·JPEG 품질·서브샘플링으로 저장하고 메타데이터 제거. 짧은 변 256px 리사이즈 → 중앙 224×224 crop → 무손실 PNG |
| 분할 | **쌍 단위** 학습 518 / 검증 114 / 테스트 110쌍(테스트 440장 = 실사 110 + AI 330). 같은 실사에서 나온 이미지는 항상 같은 분할 |

같은 캡션으로 쌍을 만든 이유는, 실사와 AI 이미지의 내용(동물, 구도, 배경)이 다르면 모델이 생성 흔적이 아니라 내용 차이로 구분해 버릴 수 있기 때문입니다. 파일 정보(크기, 해상도, JPEG 양자화 등)만 쓴 로지스틱 회귀 기준선은 AUROC 0.692로, 탐지 성능이 파일 형식 차이만으로는 설명되지 않음을 확인했습니다.

## 방법

- **Linear probing**: 사전학습 Backbone은 고정하고 특징 위에 `Linear(D, 2)` 하나만 학습. 분류기와 학습 설정이 모든 모델에서 같으므로, 성능 차이를 Backbone 특징의 차이로 해석할 수 있습니다.
- **비교 모델 9종**
  - ImageNet 분류: ResNet-18, ResNet-50, EfficientNet-B0, ConvNeXt-T, ViT-B/16, Swin-T
  - AI 탐지 전용: DRCT(ConvNeXt-Base, SD v1.4로 학습), SDXL Detector(ResNet-50, SDXL로 학습)
  - 멀티모달: CLIP ViT-L/14(이미지 인코더)
- **학습**: Adam(lr 1e-3), batch 32, 30 epoch, RandomResizedCrop과 좌우 반전, seed 42~46으로 5회 반복
- **모델 선택**: 검증 데이터의 Macro F1이 가장 높은 epoch와 임계값. 테스트에는 그 임계값을 그대로 적용
- **평가**: AUROC(seed 5개 평균)와 동물별 층화 **쌍 단위 부트스트랩** 95% 신뢰구간(2,000회). 보조 지표로 AP, 정확도, Macro F1, 두 방향 오류율

## 결과

### 1. 실사/AI 구분 성능

<p align="center"><img src="docs/figures/fig4_auroc.png" width="680" alt="모델별 AUROC"></p>

ImageNet 모델 6종은 모두 AUROC 0.98 이상으로, 가장 높은 탐지 전용 모델 DRCT(0.999)와의 차이가 작았습니다. SDXL Detector는 0.867로 가장 낮았습니다.

### 2. 왜 되는가: 사전학습 유무 비교

같은 구조를 학습 없이 무작위로 초기화해 고정하고 같은 분류기를 학습했습니다. AUROC는 0.65~0.83에 그쳤습니다(예: ConvNeXt-T 0.65 → 사전학습 시 0.995, ViT-B/16 0.83 → 0.982). EfficientNet-B0는 무작위 초기화에서 특징이 붕괴해 0.500이었습니다. 이번 실험에서 관찰한 높은 탐지 성능에는 ImageNet 사전학습이 크게 기여했습니다.

<p align="center"><img src="docs/figures/fig6_random_init.png" width="560" alt="ImageNet 가중치와 무작위 가중치 비교"></p>

### 3. 무엇을 보는가: 모양이 아닌 질감

**패치 섞기.** 테스트 이미지를 112px~픽셀 단위 칸으로 잘라 위치를 섞었습니다. 탐지와 동물 분류의 성능 유지율(원본 = 1, 무작위 = 0)을 같은 백본에서 비교했습니다. 32px로 섞어 여우의 윤곽이 사라져도 탐지는 0.92를 유지했지만, 칸이 질감보다 작아지는 8px에서는 0.17로 떨어졌습니다. 패치 경계만 흐리게 한 대조 실험에서도 32px 탐지 성능이 유지돼 새로 생긴 이음매만으로는 설명되지 않았습니다.

<p align="center"><img src="docs/figures/fig7_patch_shuffle.png" width="560" alt="패치 섞기 유지율"></p>

**가우시안 블러.** 미세한 무늬를 지우는 강한 블러(σ=4)에서도 ImageNet 모델의 AUROC는 0.87~0.93으로 유지됐습니다. 고주파 흔적 하나에만 기대는 것은 아니라는 뜻입니다. 반면 SDXL Detector는 σ=2 블러에서 실사를 AI로 잘못 판정하는 비율이 41%에서 95%로 급증했습니다.

<p align="center"><img src="docs/figures/fig10_blur.png" width="560" alt="가우시안 블러 결과"></p>

### 4. 어디를 보는가: 이미지 전체에 퍼진 근거

32×32 창을 16px씩 움직이며 가리는 **Occlusion** 맵(로짓 기준, 96장)으로 판단 근거의 위치를 봤습니다. 동물 분류는 머리와 몸통을 보지만, AI 탐지는 벽과 바닥 같은 배경도 판단에 영향을 줬습니다. 섞은 뒤의 맵을 원래 좌표로 역매핑해 비교하면, 중요 칸의 일치율은 칸이 작을수록 우연 수준(약 20%)에 가까워졌습니다(112px 46.8% → 32px 24.1% → 16px 21.3%). 그런데도 32px에서 탐지 유지율은 0.92였습니다. 중요한 칸의 순위가 바뀌어도 탐지 성능이 남았다는 점에서, 단서가 특정 부위가 아니라 이미지 여러 영역에 퍼져 있다고 해석했습니다.

<p align="center"><img src="docs/figures/fig12_occlusion.png" width="560" alt="Occlusion 맵 예시"></p>

## 한계

- 생성 모델 3종과 224×224 이미지라는 특정 조건에서만 확인했습니다.
- 평가 이미지가 440장(실사 110 + AI 330)으로 많지 않고, 상위 모델 간 AUROC 차이는 신뢰구간 안에 있습니다.
- 실사는 JPEG 압축을 두 번, 생성 이미지는 한 번 거쳤고 실사 출처도 한정돼 있어 압축 이력이나 출처의 흔적을 일부 이용했을 가능성이 남아 있습니다.
- 탐지에 쓰인 "질감"이 정확히 어떤 통계인지는 분리해 확인하지 못했습니다.

## 구현

실험 전체를 재현할 수 있도록 데이터 준비부터 학습, 평가, 설명 지도, 통계, 리포트 생성까지 하나의 파이프라인으로 구현했습니다(Python 약 6,000줄(테스트 포함), 단위·통합 테스트 53개, GitHub Actions에서 PyTorch 2.3.1 CPU 호환성 검사).

- **누수 방지**: 쌍 단위 분할, 분할 간 픽셀·파일 해시 중복 검사, 준비된 이미지와 프로토콜의 SHA-256 검증. 학습 후 샘플 ID나 데이터가 바뀌면 평가를 거부합니다.
- **재현성**: seed, 라이브러리 버전, 장치, 초기 가중치 해시를 `provenance.json`에 기록하고, 저장된 체크포인트를 재평가해 예측 CSV와 대조합니다.
- **통계**: 동물별 층화 쌍 단위 부트스트랩, 정확 McNemar 검정과 Holm 보정
- **설명 지도**: Occlusion(채널 평균·블러 대체)과 Grad-CAM, 중요 영역 제거 vs 무작위 영역 100회 제거 비교

```text
ai_detection/        AI 이미지 탐지 실험: 데이터 준비, 학습·평가, Occlusion·Grad-CAM, 통계, 후속 실험(패치 섞기·블러·무작위 가중치)
animal_training/     1차 과제 동물 분류 학습 프레임워크(공통 Trainer, 지표, 체크포인트, 멀티 seed 리포트)
team_backbones/      Backbone 6종 어댑터(ResNet, EfficientNet, ConvNeXt, ViT, Swin)
configs/             실험 설정(detection/, followup/ 고정 순열)
dataset/             실사·생성 이미지 2,968장과 manifest.csv, 품질 검수 기록
prepared/            모델 입력용 224×224 PNG(실험에 사용한 고정본)
tests/               단위·통합 테스트
docs/                보고서·발표 PDF, 그림, 실행 안내와 기술 문서
```

### 빠른 실행

```bash
git clone https://github.com/life2enjoy/ai-intro-cv1.git
cd ai-intro-cv1
python -m pip install -r requirements-detection-models.txt   # Python 3.10~3.11, torch 2.3.1
python -m unittest discover -s tests -v

python -m ai_detection inspect --manifest dataset/manifest.csv
python -m ai_detection train    --config configs/detection/all_models.json --output runs/first
python -m ai_detection compare  --run-dir runs/first --output comparison/first
```

전체 실험(9종 × 5 seed)과 후속 실험 1~4의 실행 절차는 [docs/RUNNING.md](docs/RUNNING.md)와 [docs/FOLLOWUP.md](docs/FOLLOWUP.md)에 있습니다. DRCT와 SDXL Detector 초기 가중치는 [docs/DETECTION.md](docs/DETECTION.md#models-and-checkpoints)의 안내에 따라 별도로 내려받아야 합니다.

## 팀

정성윤(대표) · 유승민 · 윤태웅 · 김형준 · 김상범

## 1차 과제: 동물 8종 분류

같은 Backbone 6종으로 동물 8종(1,046장)을 분류한 1차 과제 코드는 [`v1-animal-classification`](https://github.com/life2enjoy/ai-intro-cv1/tree/v1-animal-classification) 태그에 남아 있습니다. Backbone 6종 어댑터는 현재 `team_backbones/`에서 그대로 사용합니다. 설명은 [docs/LEGACY_ANIMAL_TRAINING.md](docs/LEGACY_ANIMAL_TRAINING.md)를 참고하세요.

| ResNet-18 | ResNet-50 | EfficientNet-B0 | ConvNeXt-T | ViT-B/16 | Swin-T |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 96.1% | 97.1% | 95.9% | 98.9% | 96.8% | 98.4% |

<sub>1차 과제 test 정확도, 10회 평균</sub>

## 데이터와 가중치 출처

- 실사 사진: [iNaturalist](https://www.inaturalist.org/). 각 사진의 저작권은 원 촬영자에게 있으며, 연구·교육 목적으로만 사용했습니다.
- 생성 모델: [Stable Diffusion v1.4](https://huggingface.co/CompVis/stable-diffusion-v1-4), [SDXL 1.0 Base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell)
- 탐지 모델: [DRCT](https://github.com/beibuwandeluori/DRCT), [SDXL Detector](https://huggingface.co/ash12321/sdxl-detector-resnet50), [CLIP](https://github.com/openai/CLIP)
