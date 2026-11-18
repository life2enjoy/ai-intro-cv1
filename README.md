후속 실험 1–4의 실행 절차는 [FOLLOWUP.md](FOLLOWUP.md)를 참고하세요.

# AI 생성 이미지 탐지 A–D · 실행 가이드

동물 8종의 실사·AI 이미지에서 **고정 백본 + 새 선형 분류기**를 비교하고,
판단에 기여한 위치를 Occlusion·Grad-CAM으로 저장합니다.
**담당자 A·B가 1–9단계를 각자 실행하고, 담당자 B가 10단계에서 결과를 취합합니다.**

| 실험 | 실행 내용 |
|---|---|
| A | ImageNet 백본 6종의 실사/AI 선형 분류기 학습 |
| B | DRCT·SDXL Detector·CLIP 백본의 실사/AI 선형 분류기 학습 |
| C | 공통 평가 96장의 탐지 Occlusion·Grad-CAM 및 가림 검증 |
| D | 같은 백본에 새 동물 8종 분류기를 실사로 학습하고 탐지 지도와 비교 |

탐지는 `mixed / sd14 / sdxl / flux` 네 조건으로 각각 학습하고, 모두 같은 최종 평가 이미지에
적용합니다. D 분류기는 백본·시드마다 한 번 학습해 네 조건에서 공유합니다.
전체 설정은 **백본 9종 × 시드 5개 × (탐지 4개 + 동물 1개) = 225회 학습**입니다.
A는 1차 과제에서 사용한 **ImageNet 특징**이며 동물 과제로 미세조정한 특징은 아닙니다.

## 두 사람의 역할 — 담당자 A / 담당자 B

아래 **담당자 이름 A·B**는 실험 이름 A–D와 구분합니다. 각자 별도 checkout/작업 경로에서 실행하세요.
같은 서버를 써도 실행 이름과 출력 경로는 분리합니다. GPU도 A는 `cuda:0`, B는 `cuda:1`처럼
실제 배정한 장치로 지정할 수 있습니다. B에는 큰 모델이 있어 학습 횟수가 실행 시간 비율은 아닙니다.

| 구분 | 담당자 A | 담당자 B |
|---|---|---|
| 백본 | ResNet-18/50, ConvNeXt-Tiny, EfficientNet-B0, ViT-B/16, Swin-T | DRCT ConvNeXt-Base, SDXL Detector ResNet-50, CLIP ViT-L/14 |
| 설정 | `configs/detection/worker_A.json` | `configs/detection/worker_B.json` |
| 담당 | 실험 A + 해당 6종의 D 학습·C/D 지도 | 실험 B + 해당 3종의 D 학습·C/D 지도 |
| 신경망 학습 | 탐지 120 + 동물 30 = **150회** | 탐지 60 + 동물 15 = **75회** |
| 파일 정보 기준선 | 실행하지 않음 | 원본/통일본·4조건·5시드 = **40회** |
| 지도 PNG/NPZ/개별 JSON | 각각 **2,304개** | 각각 **1,152개** |
| 개인 성능 행렬 | **72행** | 기준선 포함 **60행** |
| 추가 역할 | 공통 전처리 검증 후 독립 실행, 완료한 A ZIP 전달 | 공통 전처리 검증 후 독립 실행, A/B ZIP 취합과 최종 인계 |

**담당자 A의 터미널에서:**

```bash
export AD_PERSON=A
```

**담당자 B의 터미널에서:**

```bash
export AD_PERSON=B
```

이후 공통 명령은 자기 `AD_PERSON` 값으로 실행합니다. 두 사람 모두 **30 epoch, 시드 42–46,
네 탐지 조건, 동일한 batch 크기·학습률·가중치 버전·코드 커밋**을 사용합니다.
C는 `train` 뒤에 자동 실행되지 않으므로 두 사람 모두 7단계 `explain`을 실행해야 합니다.

상세 연구 조건: [DETECTION.md](DETECTION.md) · 구현 대조: [DETECTION_AUDIT.md](DETECTION_AUDIT.md) ·
실제 점검 기록: [DETECTION_VALIDATION.md](DETECTION_VALIDATION.md) ·
1차 과제 문서: [LEGACY_ANIMAL_TRAINING.md](LEGACY_ANIMAL_TRAINING.md)

## 1. 저장소와 실행 환경 준비

GitHub 접근 권한이 있는 계정으로 clone하고, **이후 명령은 저장소 루트에서 Bash로 실행**합니다.
이미 clone했다면 해당 저장소의 `ai-detection-abcd` 브랜치에서 시작합니다.

```bash
git clone --branch ai-detection-abcd https://github.com/life2enjoy/ai-intro-cv1.git
cd ai-intro-cv1
```

이미 clone한 작업 폴더에서는 `ai-detection-abcd` 브랜치에서 `git pull --ff-only`로 업데이트하세요.
전처리 데이터 약 249 MB도 함께 내려받습니다. A/B가 동일한 커밋을 사용하는지 확인하세요.

환경은 **Python 3.11 / PyTorch 2.3.1 / torchvision 0.18.1 / NumPy 1.24.4**입니다.
이미 이 조합이 설치된 서버에서는 해당 가상환경을 활성화한 뒤 아래만 실행합니다.
`2.3.1+cu121`, `2.3.1+cu118`, `2.3.1+cpu`도 같은 요구 버전으로 인식됩니다.
새 가상환경·CUDA별 wheel 설치 명령은 [환경 설치 안내](DETECTION.md)에 있습니다.

```bash
python -m pip install -r requirements-detection-models.txt
python -m pip check
python - <<'PY'
import sys, torch, torchvision, numpy
assert sys.version_info[:2] == (3, 11)
assert torch.__version__.split('+')[0] == '2.3.1'
assert torchvision.__version__.split('+')[0] == '0.18.1'
assert numpy.__version__ == '1.24.4'
print(sys.version, torch.__version__, torchvision.__version__, numpy.__version__)
print('CUDA available:', torch.cuda.is_available())
PY
python -m unittest discover -s tests -v
```

현재 **36개 중 34개 통과**, 현재 manifest가 아닌 1차 과제 annotation.csv를 요구하는
2개는 제외됐습니다. CUDA 서버에서는 `CUDA available: True`를 확인하세요.
CPU 실행도 가능하지만 전체 학습과 지도 계산에는 시간이 많이 걸립니다.

## 2. 저장소에 포함된 공통 전처리 검증 — A/B 동일

현재 저장소에는 원본 **742짝·2,968장**이 포함되어 있습니다. 두 사람이 같은 커밋을 사용하도록
`git rev-parse HEAD` 값을 먼저 맞추고, **현재 브랜치에 포함된 prepared/ 전체를 A/B가 그대로 사용**합니다.

```text
dataset/
├── manifest.csv
├── images/{real,sd14,sdxl,flux}/<animal>/<pair_id>.jpg
├── dataset_stats.json
└── audit/                         # 생성·제외 기록; 학습 입력에는 사용하지 않음
```

CSV의 `generator`는 `source`로, `valid`는 `val`로 자동 인식합니다.
`image_id`가 없으면 `real_bear_001`처럼 생성하므로 **원본 CSV를 고치지 마세요.**
이미지 경로는 CSV가 있는 폴더 기준입니다.

두 사람 모두 원본 검사를 실행합니다.

```bash
python -m ai_detection inspect --manifest dataset/manifest.csv
```

**A/B 모두** 저장소에 포함된 전처리 파일을 검증합니다. 별도 압축 파일 전달이나 재생성은 필요하지 않습니다.
저장소 루트에서 실행하세요. `SHA256SUMS`는 PNG 2,968장과 manifest·protocol 전체를 검사하며,
`shared.sha256`은 두 공통 메타데이터 파일만 빠르게 검사합니다.

```bash
sha256sum -c prepared/SHA256SUMS
sha256sum -c prepared/shared.sha256
```

전처리는 동일 원본에서 EXIF 회전 반영·RGB 변환·짧은 변 256 bilinear 리사이즈·중앙 224×224 크롭 후
PNG로 저장했습니다. **A/B 모두 `prepare`를 다시 실행하지 않고 포함된 파일을 사용합니다.**
B는 A의 전처리나 학습 완료를 기다릴 필요 없이, 자기 사전학습 가중치 준비와 아래 검사를 마치면 실행할 수 있습니다.

`inspect`의 정상 집계는 **train 2,072 / val 456 / test 440 / pairs 742**입니다.
`prepare`는 RGB·224×224 PNG와 정규화한 manifest를 만들며, 다음을 고정합니다.

- 같은 짝은 같은 split에 유지하고, 모델 점수를 보기 전에 동물별 3짝·총 96장을 선정.
- 탐지 학습 실사:AI **노출 비율 3:1**. 생성본은 유지하고 실사를 반복 노출.
- 원본·전처리 파일 해시와 학습 노출 목록을 `prepared/protocol.json`에 저장.

아래 검사로 원본 출처·전체 이미지 해시·고정 프로토콜까지 확인합니다.
`prepared/`가 없으면 먼저 해당 브랜치의 최신 커밋을 받으세요. 누락·변경된 파일이 있으면 학습을 중단하고
같은 커밋의 파일을 복구한 뒤 다시 검증하세요. 한쪽에서만 재생성한 데이터를 기존 실험에 섞지 마세요.

```bash
python - <<'PY'
import hashlib, json
from pathlib import Path
from ai_detection.manifest import inspect
from ai_detection.experiment import validate_protocol
manifest = Path('prepared/manifest.csv')
rows, _ = inspect(manifest)
protocol = json.loads(manifest.with_name('protocol.json').read_text(encoding='utf-8'))
validate_protocol(manifest, rows, protocol)
assert hashlib.sha256(Path('dataset/manifest.csv').read_bytes()).hexdigest() == protocol['manifest_sha256'], '원본 manifest와 전처리 출처가 다릅니다.'
print('Prepared images:', len(rows), 'Common sample:', len(protocol['sample_image_ids']))
PY
```

정상 출력은 **2,968장·공통 96장**입니다. 이후 split·원본·전처리·표본 목록을 바꾸면
새 실험으로 취급해야 하며, 기존 학습과 재평가·지도 결과에 섞으면 안 됩니다.

## 3. 사전학습 가중치 준비와 검사

**가중치는 Git에 포함되지 않습니다.** 이 서버에서 검증한 파일도 다른 서버로 자동 복사되지 않습니다.
**아래 DRCT·SDXL 수동 다운로드는 B만** 수행합니다. A는 다음 가중치 검사로 넘어갑니다.
DRCT ZIP은 약 4.18 GB이고, 추출할 체크포인트는 약 355 MB입니다.
`curl`, `unzip`을 사용할 수 있는 환경에서 다음을 실행합니다. 이미 검증한 파일이 있으면 다운로드는 생략합니다.

```bash
if [ "$AD_PERSON" = B ]; then
  mkdir -p weights/sdxl weights/drct .cache
  curl -fL --retry 3 \
    https://huggingface.co/ash12321/sdxl-detector-resnet50/resolve/7cf3d3c882abbe51719835bce13fc37e9189d4ba/best.pth \
    -o weights/sdxl/best.pth
  curl -fL --retry 3 \
    https://modelscope.cn/datasets/BokingChen/DRCT-2M/resolve/ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9/pretrained.zip \
    -o .cache/drct-pretrained.zip
  unzip -p .cache/drct-pretrained.zip \
    pretrained/DRCT-2M/sdv14/convnext_base_in22k_224_drct_amp_crop/14_acc0.9996.pth \
    > weights/drct/14_acc0.9996.pth
fi
```

아래 검사는 **자기 담당 가중치(A 6종 / B 3종)를 미리 로드**합니다. DRCT·SDXL의 SHA256을 확인하고,
ImageNet·CLIP은 최초 실행 시 공식 가중치를 내려받습니다. 오프라인 서버라면 인터넷이 되는 환경에서
이 검사를 끝내고 `weights/`와 Torch·CLIP 캐시를 함께 옮기세요.

```bash
python - <<'PY'
import gc, json, os, torch
from pathlib import Path
from ai_detection.backbones import digest
from animal_training.backbone import load_backbone
person = os.environ['AD_PERSON']
config = json.loads(Path(f'configs/detection/worker_{person}.json').read_text(encoding='utf-8'))
for name, spec in config['models'].items():
    kwargs = spec.get('kwargs', {})
    if 'checkpoint' in kwargs:
        assert digest(kwargs['checkpoint']) == kwargs['sha256'], name + ': SHA256 mismatch'
    backbone = load_backbone(spec['factory'], **kwargs).eval()
    with torch.no_grad():
        features = backbone(torch.zeros(1, 3, 224, 224))
    assert tuple(features.shape) == (1, backbone.feature_dim), name
    print(name, 'OK:', tuple(features.shape), flush=True)
    del backbone, features
    gc.collect()
PY
```

자기 담당 모델 모두(A 6종 / B 3종)가 통과해야 다음으로 진행합니다. 캐시 기본 위치는 Torch의
`~/.cache/torch/hub/checkpoints/`, CLIP의 `~/.cache/clip/`입니다.
가중치 버전·특징 위치·Seen 근거는 [상세 가이드](DETECTION.md)에 있습니다.

## 4. 실행 이름·장치 지정과 1 epoch 점검

같은 터미널에서 아래 변수를 사용합니다. 새 터미널이나 tmux 세션에서는 **같은 값으로 다시 설정**하세요.
`AD_RUN`은 기존 결과와 겹치지 않는 이름으로 정합니다.

```bash
export AD_RUN="ad_${AD_PERSON}_v1"       # A: ad_A_v1 / B: ad_B_v1
export AD_CONFIG=".cache/${AD_RUN}.json"
export AD_DEVICE=cuda                 # CPU 서버의 실행 점검은 cpu로 변경
mkdir -p .cache
python - <<'PY'
import copy, json, os, torch
from pathlib import Path
if os.environ['AD_DEVICE'].startswith('cuda') and not torch.cuda.is_available():
    raise RuntimeError('CUDA를 사용할 수 없습니다. 환경을 확인하거나 AD_DEVICE=cpu로 명시하세요.')
person = os.environ['AD_PERSON']
config = json.loads(Path(f'configs/detection/worker_{person}.json').read_text(encoding='utf-8'))
config['device'] = os.environ['AD_DEVICE']
config['manifest'] = 'prepared/manifest.csv'
Path(os.environ['AD_CONFIG']).write_text(json.dumps(config, indent=2) + '\n', encoding='utf-8')
smoke = copy.deepcopy(config)
name = 'resnet18' if person == 'A' else 'sdxl_resnet50'
smoke.update(models={name: config['models'][name]}, seeds=[42], epochs=1)
target = Path(f".cache/{os.environ['AD_RUN']}_smoke.json")
target.write_text(json.dumps(smoke, indent=2) + '\n', encoding='utf-8')
print('Saved:', os.environ['AD_CONFIG'], target)
PY
python -u -m ai_detection train \
  --config ".cache/${AD_RUN}_smoke.json" --output "runs/${AD_RUN}_smoke"
```

점검은 **A: ResNet-18 / B: SDXL Detector ResNet-50**, 각각 시드 42·1 epoch로
탐지 4개와 동물 분류기 1개를 실행합니다. `runs/${AD_RUN}_smoke/<모델>/seed_42/`에
5개 작업 폴더가 생기는지 확인하세요.
이 결과는 아래 본 실험과 별도 보관하며, 본 실험 집계 폴더에 복사하지 않습니다.

## 5. 본 실험 A·B 및 D 분류기 학습

생성한 `$AD_CONFIG`를 확인합니다. 기본값은 **A 6개 / B 3개 백본, 30 epoch, 시드 42–46,
탐지 4조건, batch 32, Adam 0.001**입니다. 백본은 고정하고 새 선형층만 학습합니다.
D의 동물 분류기는 고유 학습 실사 518장만 사용합니다.

```bash
set -o pipefail
python -u -m ai_detection train --config "$AD_CONFIG" --output "runs/${AD_RUN}" \
  2>&1 | tee ".cache/${AD_RUN}_train.log"
```

오류가 나면 후속 단계로 넘어가지 마세요. 진행 내용은 작업별 `history.json`에 epoch마다 갱신되고,
터미널에는 작업 완료가 출력됩니다. 서버 연결이 끊겨도 유지되는 tmux 등의 세션 사용을 권합니다.

```text
runs/<AD_RUN>/
├── config.json / provenance.json / data_summary.json
├── manifest.csv / protocol.json / conditions.json
└── <backbone>/seed_<seed>/
    ├── detection/              # mixed
    ├── detection_sd14/
    ├── detection_sdxl/
    ├── detection_flux/
    └── animal/                 # 네 탐지 조건에서 공유하는 D 분류기
```

각 작업은 `best.pt`, `history.json`, `backbone.json`, `predictions.csv`, `metrics.json`을 저장합니다.
탐지 작업은 `condition.json`도 저장합니다. 본 실험의 `history.json`은 각각 30개 epoch 기록이어야 합니다. 각자 실행이 끝나면 **A 150개 / B 75개의 best.pt·예측 CSV·지표 JSON**이
있어야 하며 예측 CSV는 각각 최종 평가 440행입니다. `train`이 이미 최종 평가까지 수행합니다.
임계값·최적 epoch는 검증에서만 정하고, 생성 모델별 최종 평가에 그대로 적용합니다.

체크포인트마다 백본 가중치도 포함되어 전체 보관 용량은 수십 GB 이상입니다.
공통 전처리 이미지·manifest·protocol·체크섬은 `prepared/`에 포함되어 Git으로 공유됩니다.
사전학습 가중치·학습 체크포인트·결과 폴더는 Git에서 제외되므로 별도 보관해야 합니다.

저장 모델의 재평가는 필요할 때 아래로 실행합니다. 재학습하지 않으며, 후속 집계는 원래 `runs/`를 사용합니다.

```bash
python -u -m ai_detection evaluate --config "$AD_CONFIG" \
  --run-dir "runs/${AD_RUN}" --output "reevaluated/${AD_RUN}"
```

## 6. 파일 정보 기준선 — B만 원본·통일본 둘 다 실행

**A는 이 단계를 생략하고 7단계로 갑니다. B만** 다음 두 명령을 실행합니다.
모든 생성 모델별 조건을 포함하도록 옵션을 명시합니다. 기본 시드 42–46을 사용하므로
본 실험과 시드 집합이 같습니다. **원본 측 manifest는 `dataset/manifest.csv`**입니다.

```bash
if [ "$AD_PERSON" = B ]; then
  python -u -m ai_detection baseline --manifest dataset/manifest.csv \
    --protocol prepared/protocol.json --output "runs/${AD_RUN}/metadata_before" \
    --training-conditions mixed sd14 sdxl flux
  python -u -m ai_detection baseline --manifest prepared/manifest.csv \
    --output "runs/${AD_RUN}/metadata_after" \
    --training-conditions mixed sd14 sdxl flux
fi
```

출력은 각각 `seed_<seed>/detection*` 아래의 `predictions.csv`, `metrics.json`, `baseline.json`,
`condition.json`입니다. 두 기준선을 합해 **40개 예측 CSV**가 추가됩니다.
픽셀·파일명·ID는 특징으로 쓰지 않고 파일 크기·해상도·형식·JPEG 양자화 정보만 사용합니다.
여기서 원본은 업로드된 JPEG이며, audit에만 기록된 과거 PNG를 직접 평가하는 것은 아닙니다.

## 7. C·D 지도와 정량 비교 — 공통 96장 전체

```bash
python -u -m ai_detection explain --config "$AD_CONFIG" \
  --run-dir "runs/${AD_RUN}" --output "explanations/${AD_RUN}"
```

대표 시드 **42**를 사용합니다. 공통 표본을 바꾸지 않으며, 저장된 동물 분류기를 재사용합니다.
**A: 6 × 4 × 96 = 2,304개 / B: 3 × 4 × 96 = 1,152개 비교 PNG**가 생성됩니다.

| 산출물 | 내용 |
|---|---|
| `<backbone 또는 backbone__train_조건>/*.png` | 원본·평균 가림·흐림 가림·정답 동물 과제·Grad-CAM을 나란히 표시 |
| 같은 이름의 `*.npz` | 부호를 유지한 지도 배열과 평균 가림 패치별 점수 감소 |
| 같은 이름의 `*.json` | ID·점수·정오답 유형, 지도 Spearman·상위 20% IoU, 중요 영역/무작위 가림 비교 |
| `statistics.json` | 전체 이미지별 수치 모음 |
| `index.html` | 지도 탐색 화면 |
| `provenance.json` | 학습 실행·고정 표본과의 연결 정보 |

PNG·NPZ·개별 JSON은 각각 **A 2,304개 / B 1,152개**여야 합니다. 가림 계산이 많아 이 단계도 시간이 걸립니다.
상수 지도나 양의 기여도 부족은 사유와 함께 `null`로 기록되며 계산 실패와 구분합니다.
모델별 색상 척도는 독립적이므로 밝기 자체를 모델 간 비교하지 않습니다. 동물 마스크는 사용하지 않습니다.

## 8. 시드 집계·불확실성·생성 모델별 성능표

```bash
python -u -m ai_detection compare \
  --run-dir "runs/${AD_RUN}" --output "comparison/${AD_RUN}"
```

| 산출물 | 내용 |
|---|---|
| `summary.json` | 전체·동물별·생성 모델별 평균/표준편차, 전체 지표의 대표 시드 bootstrap 구간 |
| `generator_matrix.csv` / `.json` | 학습 생성 모델 × 평가 생성 모델의 3×3 표와 mixed 비교 행 |
| `comparisons.json` | 모델·조건 간 정오답 비교, 짝 단위 정확도 차이 구간, McNemar/Holm |
| `animal_summary.json` | D의 전체·실사·생성 모델별 동물 정확도 요약 |
| `inputs.json` | 집계 입력 해시 |

각자 집계한 행렬은 **A 72행 / B 60행(기준선 포함)**입니다. 10단계의 통합 행렬은
11개 모델군(백본 9 + 기준선 2) × 학습 4조건 × 평가 3종 = **132행**입니다.
각 행의 평가는 같은 실사 110장 + 해당 생성본 110장입니다. AUROC·AP를 주 지표로,
Macro F1·정확도·두 오분류율·support·비율을 함께 봅니다. 표준편차는 시드 변동,
95% bootstrap 구간은 대표 시드의 짝 단위 표본 불확실성을 나타냅니다.
지표는 0–1 범위입니다. 전체 평가와 생성 모델별 평가는 AI 비율이 달라 AP를 그대로 비교하지 않습니다.
표의 학습 포함/미포함은 이번 선형 분류기 기준이며 백본의 과거 Seen/Unseen과 구별합니다.
혼합 학습은 학습 AI 장수도 더 많으므로, 성능 차이를 다양성의 효과만으로 해석하지 않습니다.

## 9. 최종 공유 폴더·ZIP 생성과 인수인계

```bash
python -u -m ai_detection export --run-dir "runs/${AD_RUN}" \
  --comparison "comparison/${AD_RUN}" --explanations "explanations/${AD_RUN}" \
  --output "reports/${AD_RUN}"
```

`reports/${AD_RUN}/index.html`을 브라우저에서 열고, 아래 산출물을 확인합니다.

| 위치 | 확인할 결과 |
|---|---|
| `performance.csv` | 작업·시드·하위 집단별 성능 및 평가 구성 |
| `seed_summary.csv` | 탐지 지표의 시드 평균/표준편차와 대표 시드 구간 |
| `comparison/` | 생성 모델별 표·모델 비교·D 요약 |
| `explanations/` | PNG·NPZ·JSON과 이미지별 백본/조건 비교 |
| `runs/` | 예측·학습 이력·설정·가중치 출처·분할/표본 정보 |
| `checksums.json` | 공유 폴더 파일들의 SHA256 |
| `reports/${AD_RUN}.zip` | 위 내용을 묶은 공유용 압축 파일 |

**ZIP에는 best.pt와 사전학습 가중치가 없습니다.** 공유 ZIP과 함께 원본 `runs/${AD_RUN}/`,
원본/전처리 데이터, `weights/`·Torch/CLIP 캐시, 실행 설정·로그를 별도 보관하세요. 그래야 모델 재평가와 지도 재생성이 가능합니다.
이미지·짝 ID와 점수는 예측 CSV에 보존되어 후속 사람 판단 실험에도 연결할 수 있습니다.

담당자별 파일 수를 터미널에서도 확인합니다. 예측·지표 파일은 각각
**A 150개 / B 115개(학습 75 + 기준선 40)**입니다.

```bash
find "runs/${AD_RUN}" -name best.pt | wc -l                 # A: 150 / B: 75
find "runs/${AD_RUN}" -name predictions.csv | wc -l         # A: 150 / B: 115
find "runs/${AD_RUN}" -name metrics.json | wc -l            # A: 150 / B: 115
find "explanations/${AD_RUN}" -name '*.png' | wc -l          # A: 2304 / B: 1152
find "explanations/${AD_RUN}" -name '*.npz' | wc -l          # A: 2304 / B: 1152
find "explanations/${AD_RUN}" -mindepth 2 -name '*.json' | wc -l  # A: 2304 / B: 1152
```

실행 모델·시드를 줄였다면 기대 개수도 그 구성에 맞춰 계산하세요. 파일 수만 맞아도 완료한 것은
아닙니다. 학습 이력의 epoch 수와 예측 행 수, 집계의 시드 수까지 함께 확인합니다.

### 담당자별 완료 확인

- [ ] 환경·전체 테스트·담당 가중치 사전 검사가 통과했다.
- [ ] 원본 검사와 전처리 검사가 통과하고 공통 96장 목록이 고정됐다.
- [ ] 1 epoch 점검과 본 실험 결과를 분리했다.
- [ ] A 150개 / B 75개 학습 작업의 checkpoint·440행 예측·지표가 모두 있다.
- [ ] B는 원본/통일본 기준선의 40개 예측 파일을 추가했다.
- [ ] PNG·NPZ·개별 JSON이 각각 A 2,304개 / B 1,152개다.
- [ ] 개인 성능 행렬 A 72행 / B 60행과 D·불확실성·모델 비교 결과가 있다.
- [ ] 최종 HTML을 열어 표·이미지 링크를 확인했고 ZIP과 원본 결과를 보관했다.

## 10. 최종 취합 — 담당자 B

A는 **reports/ad_A_v1.zip**을 B에게 전달합니다. B는 자신의 **reports/ad_B_v1.zip**과 함께
새 폴더에 풉니다. 실행 이름을 변경했다면 아래 경로도 실제 이름으로 바꾸세요.

```bash
mkdir -p received
# A에게 받은 ZIP 경로를 실제 경로로 바꿉니다.
unzip /path/to/ad_A_v1.zip -d received/A
unzip reports/ad_B_v1.zip -d received/B
python scripts/collect_split_results.py \
  --a received/A --b received/B --output runs/ad_combined_v1
python -u -m ai_detection compare \
  --run-dir runs/ad_combined_v1 --output comparison/ad_combined_v1
python -u -m ai_detection export --run-dir runs/ad_combined_v1 \
  --comparison comparison/ad_combined_v1 --output reports/ad_combined_v1
```

취합 도구는 두 사람의 **학습 조건·코드 커밋·고정 데이터·표본**, 전달 파일 체크섬,
5개 시드·30 epoch·440행 예측, 공통 96장의 PNG/NPZ/JSON과 B의 기준선이 갖춰졌는지 확인합니다.
불일치나 누락이 있으면 취합하지 않습니다. 학습 당시 코드에 미커밋 수정이 없어야 합니다.

통합 집계에는 9개 백본과 기준선 2개가 들어가며, 생성 모델별 행렬은 **132행**입니다.
A/B 간 모델 비교도 이 단계에서 계산합니다. 원래 실행 정보는 `source_runs/A`, `source_runs/B`에
따로 보존하며, 이 취합 폴더는 **가중치가 없는 수치 집계용**입니다. 여기에서 재학습·지도 재생성을 하지 않습니다.

두 실행의 환경·출처 정보가 서로 다르므로 지도 폴더를 임의로 합치거나 provenance를 고쳐서
`export --explanations`에 넣지 않습니다. **최종 인계물은 세 ZIP**입니다.

| 최종 인계물 | 들어 있는 결과 |
|---|---|
| `ad_A_v1.zip` | A의 6개 백본 결과와 C·D 지도 2,304개 |
| `ad_B_v1.zip` | B의 3개 백본 결과·기준선과 C·D 지도 1,152개 |
| `ad_combined_v1.zip` | 9개 백본·기준선의 통합 수치표·132행 성능 행렬·교차 모델 비교 |

A와 B의 `explanations/index.html`을 열어 **같은 image_id**로 지도도 비교합니다.
전체 지도 3,456개는 A/B ZIP에 보존되어 있습니다. 세 ZIP을 한 번에 전달하려면 묶습니다.

```bash
mkdir -p handoff
cp /path/to/ad_A_v1.zip handoff/ad_A_v1.zip
cp reports/ad_B_v1.zip handoff/ad_B_v1.zip
cp reports/ad_combined_v1.zip handoff/ad_combined_v1.zip
tar -czf handoff/ad_v1_all_results.tgz -C handoff \
  ad_A_v1.zip ad_B_v1.zip ad_combined_v1.zip
```

두 사람 모두 자신의 원본 runs/와 checkpoint는 별도 보관합니다. 위 전달용 ZIP에는 checkpoint가 없습니다.

## 11. 중단·오류·재실행

출력 폴더를 덮어쓰지 않으며 **자동 resume는 없습니다.** 실패한 단계의 로그를 확인하고,
해당 단계만 새로운 출력 경로로 재실행하세요. `explain/compare/export`에는 재학습이 필요 없습니다.
학습이 중단됐다면 완료된 작업을 보존하고, 별도 config/새 run에서 미완료 모델·시드를 실행한 뒤
같은 설정·데이터·시드·출처의 결과를 완전한 작업 폴더 단위로 모아야 합니다. 자동 병합 기능은 없습니다.
학습 루트의 config/provenance/protocol과 C·D에 필요한 seed_42의 네 탐지 작업·animal 작업도 유지하세요.
`compare`는 다른 평가 ID나 시드 집합을 거부하고, `export`는 오래된 집계·다른 실행의 지도를 거부합니다.

학습 OOM은 모든 모델에 적용할 batch 크기를 조정해 새 실험으로 시작하세요. `explain`은 이미 이미지
한 장씩 처리하므로 batch 크기를 줄여도 메모리가 줄지 않습니다. 충분한 VRAM 또는 CPU가 필요합니다.
학습 조건·split·표본·가중치를 임의로 바꾸거나, smoke 결과를 본 실험 폴더에 섞어서 오류를 우회하지 마세요.
