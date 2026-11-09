# 동물 이미지 분류 공통 Training Framework

이 프로젝트는 dataset, DataLoader, classification head, 학습, 평가, checkpoint를 제공합니다.
**이 브랜치는 모델별 백본 6종과 별도 AI 생성 이미지 탐지 A–D 파이프라인을 제공합니다.**


## 2차 과제: AI 생성 이미지 탐지 A–D

현재 `dataset/manifest.csv`는 742짝·2,968장의 실사/생성 이미지 데이터입니다.
2차 과제는 `python -m ai_detection`으로 실행합니다. 아래의 `animal_training`
명령과 annotation.csv 데이터 설명은 1차 과제용이므로, 현재 manifest 데이터에는
별도 가이드를 사용하세요.

- [설치·데이터·학습·시각화·리포트 실행 가이드](DETECTION.md)
- [실험 계획 대조 기록](DETECTION_AUDIT.md)
- [전체 환경 및 실제 데이터 점검 기록](DETECTION_VALIDATION.md)

```bash
python -m ai_detection inspect --manifest dataset/manifest.csv
python -m ai_detection prepare --manifest dataset/manifest.csv --output prepared
python -m ai_detection train --config configs/detection/smoke_resnet18.json --output runs/smoke
```

`smoke_resnet18.json`은 실행 점검용 1 epoch·시드 42 설정입니다. 본 실험은
`configs/detection/all_models.json`의 30 epoch·시드 42–46 설정을 사용합니다.
가중치 준비와 GPU 설정은 실행 가이드를 확인하세요.

```text
CSV + Images → Dataset/DataLoader → Backbone → [B,D] → Linear(D,C) → raw logits
                                                        ↓
                                             Trainer / Validation / Checkpoint
                                                        ↓
                                               Final Test Evaluation
```

## 실제 Dataset 구조와 확인 결과

```text
dataset/
├── annotation.csv       # train labels, 730 rows
├── train/               # 730 JPG images, e.g. 0001.jpg
├── val/
│   ├── label.csv        # 159 rows
│   └── *.jpg            # 159 images
└── test/
    ├── label.csv        # 157 rows
    └── *.jpg            # 157 images
```

train CSV는 `filename,label,annotator1,annotator2,notes,` 헤더를 사용합니다.
끝의 빈 column과 annotation 부가 정보는 label로 사용하지 않습니다.
예: `0001.jpg → cat`, `0003.jpg → dog`.
val/test CSV는 `filename,label` 헤더이며, 각 split 폴더에서 이미지를 찾습니다.
예: val의 `0002.jpg → dog`, test의 `0005.jpg → fox`.
split을 새로 만들거나 CSV의 annotation을 임의로 변경하지 않습니다.
`AnimalDataset.records`에 원본 CSV 부가 정보도 보존됩니다.

2026-10-06에 전체 **1,046장**을 decode했습니다. 모두 RGB이고 원본 크기는 다양합니다.
CSV 중복 filename, 누락 이미지, 라벨 없는 이미지, split 간 filename 중복은 없었습니다.
DataLoader 생성 시에도 이 대응 관계와 알려진 label 여부를 검증합니다.
동일 이미지 내용까지 찾는 hash 중복 검사는 수행하지 않았습니다.

클래스 순서는 CSV 등장 순서나 알파벳순이 아니라 다음 고정 mapping을 사용합니다.

| Class | Index | Train | Validation | Test |
|---|---:|---:|---:|---:|
| dog | 0 | 376 | 85 | 80 |
| cat | 1 | 183 | 39 | 40 |
| deer | 2 | 82 | 16 | 17 |
| fox | 3 | 33 | 7 | 8 |
| bear | 4 | 18 | 4 | 5 |
| rabbit | 5 | 14 | 3 | 3 |
| squirrel | 6 | 11 | 3 | 2 |
| wolf | 7 | 13 | 2 | 2 |
| Total | | 730 | 159 | 157 |

```bash
python -m animal_training inspect --verify-images
```

이 명령은 pretrained model 없이 CSV/이미지 검증과 클래스 분포 확인을 할 수 있습니다.

## 파일별 책임

```text
animal_training/
├── config.py       # defaults and JSON validation
├── data.py         # real CSV datasets, transforms, loaders, imbalance options
├── backbone.py     # Backbone / Preprocessing contract and factory loader
├── model.py        # automatic Linear head, contract checks, fine-tuning policy
├── trainer.py      # configurable training, validation selection, evaluation
├── metrics.py      # accuracy, precision, recall, F1, confusion matrix
├── checkpoint.py   # atomic save, compatible model/optimizer load
├── dummy.py        # random DummyBackbone, pipeline tests only
├── cli.py          # inspect / train / evaluate / smoke
└── __main__.py
configs/default.json
tests/test_framework.py
requirements.txt
```

Trainer에는 특정 architecture의 layer 이름, feature dimension 또는 전처리 상수가 없습니다.
실제 forward는 `AnimalClassifier` 안에서 아래처럼 실행합니다.

```python
features = self.backbone(images)
logits = self.classifier(features)
# Trainer:
loss = self.criterion(logits, labels)
```

## 기본 설정과 실행

| 설정 | 기본값 |
|---|---|
| Classes / num_classes | 위 8 classes / 8 |
| Baseline | ImageNet pretrained ResNet-18, backbone 전체 freeze |
| Classifier | `nn.Linear(backbone.feature_dim, num_classes)` |
| Input | baseline 224 × 224; 다른 모델은 모델 metadata 사용 |
| Loss | CrossEntropyLoss |
| Optimizer | Adam |
| Learning rate | 1e-3 |
| Batch size | 32 |
| Epochs | 10 |
| Random seed | 42 |
| Imbalance correction | none |
| Checkpoint selection | validation macro F1 최대값 |
| Device | auto: CUDA 사용 가능 시 CUDA, 아니면 CPU |

로컬 검증 환경은 Python 3.10, torch 2.3.1, torchvision 0.18.1입니다.
새 환경에서는 `python -m pip install -r requirements.txt`로 공통 의존성을 설치합니다.
torch 2.3.1 / torchvision 0.18.1과 NumPy, Pillow, matplotlib 버전을 고정했습니다.
모든 branch에서 Python 3.10과 같은 requirements를 사용하고, CPU/CUDA wheel은 실행 장비에 맞춥니다.
모델 전용 추가 의존성이 필요하면 해당 branch에서 별도 requirements 파일에 명시하고 공통 파일은 유지합니다.
실제로 사용한 라이브러리 버전, device, GPU, CUDA/cuDNN, CPU thread 수는 `config.json`에 기록됩니다.
VESSL/Linux에서도 notebook 대신 repository root에서 독립 가상환경으로 실행할 수 있습니다:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

기존 시스템 환경의 `pip check`에는 학습과 무관한 `pygobject`의 `pycairo` 누락이 있습니다.
위 가상환경은 시스템 패키지를 상속하지 않으며, 공통 학습 의존성만 설치합니다.
JSON config보다 CLI override가 우선입니다. 데이터·출력 경로는 명령 실행 directory 기준입니다.
`train`은 기본적으로 seed 42–51의 10회 실험을 실행하고 `outputs/<model_name>/<group_id>/`를 자동 생성합니다.
각 실행은 그 아래 `seed_<seed>/`에 저장합니다. `--single-seed` 실행은 `outputs/<model_name>/<experiment_id>/`를 사용합니다.
Group/실험 ID 기본값은 UTC 시간 + 무작위 suffix입니다. 지정한 기존 결과는 덮어쓰지 않습니다.
현재 VESSL checkout은 `/root/ai_intro_cv1`, 데이터는 `/root/dataset`이므로 `--data-root ../dataset`을 사용합니다.

`configs/default.json`의 기본 factory는 `team_backbones.resnet18:create_backbone`입니다.
**이 브랜치에는 `team_backbones.resnet18`이 포함되어 있습니다.**
factory는 `pretrained=True`를 받아 ImageNet pretrained weight와
224 × 224 preprocessing metadata를 제공합니다.
미구현 모듈로 학습을 실행하면 모델 추가 방법을 안내하는 오류를 내며 Dummy로 대체하지 않습니다.

1차 과제 데이터 경로를 지정한 실행 예시:

```bash
python -m animal_training train --config configs/default.json --data-root ../dataset

# 단일 seed만 학습하려면 명시적으로 선택합니다.
python -m animal_training train --single-seed --seed 42 \
  --config configs/default.json --data-root ../dataset

python -m animal_training train \
  --backbone team_backbones.my_model:create_backbone \
  --backbone-kwargs '{"pretrained": true}' \
  --data-root ../dataset --model-name my_model \
  --batch-size 16 --epochs 20 --learning-rate 0.0001 \
  --output-dir outputs

# 저장된 설정과 동일한 factory/전처리를 사용해 최종 test 재평가
python -m animal_training evaluate \
  --config outputs/my_model/<group_id>/seed_42/config.json \
  --checkpoint outputs/my_model/<group_id>/seed_42/best_model.pt \
  --output-dir outputs --experiment-id re_evaluation
```

`input_size: null`은 모델이 제공하는 input size를 그대로 사용한다는 의미입니다.
baseline 모델의 metadata 기본은 224 × 224입니다.
`--input-size 384 384`를 명시하면 crop과 평가 resize를 해당 크기로 override합니다.
모델이 다른 size를 실제로 지원하는지 모델 담당자가 확인해야 합니다.
`--classes ... --num-classes ...`로 다른 분류 과제에도 확장할 수 있습니다.
optimizer는 `--optimizer Adam` (default), `AdamW`, `SGD`를 지원하며
`--optimizer-kwargs '{"weight_decay": 0.01}'` 등으로 추가 옵션을 지정합니다.
loss 기본은 `--loss CrossEntropyLoss`이고, raw logits/class indices를 받는
`MultiMarginLoss`로도 변경할 수 있습니다.
`--loss-kwargs '{"label_smoothing": 0.1}'`로 CrossEntropyLoss 옵션을 지정할 수 있습니다.
epoch loss 집계를 위해 loss의 reduction은 mean을 사용합니다.

## Model Integration Contract

### Backbone Input

```text
images: torch.Tensor
shape:  [B, 3, H, W]
dtype:  float32
```

Dataset이 RGB 변환, train augmentation, resize/crop, `[0,1]` tensor 변환,
모델 metadata 기반 normalization을 처리합니다. Backbone은 이미 전처리된 tensor를 받습니다.
Backbone 내부에서 같은 normalization을 중복 적용하지 않습니다.
H/W는 `backbone.preprocessing.input_size` 또는 명시적인 config override입니다.

### Backbone Output

```text
features: torch.Tensor
shape:    [B, D]
dtype:    float32 (현재 mixed precision을 사용하지 않는 pipeline)
D:        해당 architecture의 native final feature dimension
```

batch 크기와 tensor device를 유지합니다. 출력은 feature vector이며 classifier logits가 아닙니다.
CNN은 spatial pooling/flatten을 끝내서 반환합니다.
Transformer는 모델 담당자가 CLS-token 또는 pooling 처리를 완료해야 합니다.
`[B,N,D]` token sequence, `[B,D,H,W]` feature map, tuple/dict를 그대로 반환하면 contract 오류입니다.
framework에는 feature dimension을 512로 맞추는 projection이 없습니다.

### Required metadata

```python
feature_dim: int                  # positive native D
preprocessing: Preprocessing     # model-specific preprocessing
```

모델은 `torch.nn.Module`이어야 하며, `Backbone`을 상속하면 규격을 쉽게 확인할 수 있습니다.
모든 파라미터와 buffer는 정상적인 submodule/parameter/buffer로 등록해야 `.to(device)`,
freeze, state_dict, optimizer가 동작합니다. Backbone이 직접 optimizer를 만들거나
classification head를 학습하거나 `train()`/`eval()`을 무시하지 않습니다.

```python
from animal_training.backbone import Preprocessing

preprocessing = Preprocessing(
    input_size=(224, 224),         # (H, W), 기본 baseline
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    resize_size=256,              # eval shorter edge, then CenterCrop
    interpolation="bilinear",    # also bicubic / nearest
)
```

위 normalization은 기본 ImageNet 예시입니다. 다른 pretrained weights는 그 weights의
input size / mean / std / interpolation / eval resize 설정을 제공합니다.
`resize_size=(H,W)`이면 직접 resize하고, `None`이면 input size로 직접 resize합니다.
train은 RandomResizedCrop + RandomHorizontalFlip, val/test는 deterministic resize + CenterCrop입니다.
전처리 정책 확장은 `data.build_transforms`에서 처리하며 Trainer를 변경하지 않습니다.

### 일반적인 feature dimension 예시

아래 값은 대표 architecture의 **참고 예시**입니다. 변형이나 구현체에서 dimension이 바뀔 수 있습니다.
실제 코드는 항상 모델이 제공한 `feature_dim`을 사용하며 이 표를 lookup하지 않습니다.

| Model | 일반적인 native D |
|---|---:|
| ResNet-18 | 512 |
| ResNet-50 | 2048 |
| EfficientNet-B0 | 1280 |
| ConvNeXt-Tiny | 768 |
| ViT-B/16 | 768 |
| Swin-T | 768 |

```text
ResNet-18:       image → backbone → [B,512]  → Linear(512,8)
ResNet-50:       image → backbone → [B,2048] → Linear(2048,8)
EfficientNet-B0: image → backbone → [B,1280] → Linear(1280,8)
ConvNeXt-Tiny:   image → backbone → [B,768]  → Linear(768,8)
ViT-B/16:        image → backbone → [B,768]  → Linear(768,8)
Swin-T:          image → backbone → [B,768]  → Linear(768,8)
```

framework가 `nn.Linear(backbone.feature_dim, num_classes)`를 생성합니다.
head 출력은 `[B,8]` raw logits이며 **softmax를 적용하지 않습니다**.
CrossEntropyLoss가 logits를 받으며 평가 metric은 argmax를 사용합니다.

### 새로운 backbone 추가 skeleton

1. pretrained 모델 담당자가 feature extractor와 weight 로딩을 구현합니다.
2. final classifier를 제거하고 최종 feature pooling을 구현합니다.
3. `feature_dim`, `preprocessing`, `forward`를 가진 module을 factory에서 반환합니다.
4. JSON config 또는 `--backbone module:create_backbone`로 연결합니다. Trainer 수정은 필요 없습니다.

```python
# team_backbones/my_model.py
import torch
from animal_training.backbone import Backbone, Preprocessing


class MyBackbone(Backbone):
    def __init__(self, feature_extractor, native_dim, preprocessing):
        super().__init__()
        self.encoder = feature_extractor
        self.feature_dim = native_dim
        self.preprocessing = preprocessing

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        # 이 example의 encoder는 이미 pooling을 마친 [B,D]를 반환합니다.
        # token/map을 반환하는 encoder는 여기서 CLS/pooling/flatten을 처리합니다.
        return features


def create_backbone(pretrained=True):
    # 아래 loader는 모델 담당자가 구현하는 함수입니다.
    # native_dim과 spec은 선택한 모델/weights에서 얻으며 framework 표를 lookup하지 않습니다.
    encoder, native_dim, spec = load_team_feature_extractor(pretrained=pretrained)
    return MyBackbone(encoder, native_dim, spec)
```

`load_team_feature_extractor`는 skeleton의 placeholder이며 이 framework에 포함된 함수가 아닙니다.
factory의 인자는 `--backbone-kwargs` JSON object 또는 config의 `backbone_kwargs`로 전달합니다.

## Freeze와 Fine-tuning

| Mode | 학습 대상 | Backbone mode |
|---|---|---|
| `classifier` (default) | 새 Linear head만 | backbone 전체 eval, gradients 없음 |
| `partial` | 선택한 backbone submodule + head | 선택 submodule만 train, 나머지 eval |
| `full` | backbone 전체 + head | backbone 전체 train |

```bash
# 전체 freeze / 전체 fine-tuning
python -m animal_training train --config configs/default.json --freeze-backbone
python -m animal_training train --config configs/default.json --no-freeze-backbone

# 예시 이름은 팀원이 등록한 실제 submodule 경로에 맞춰 바꿉니다.
python -m animal_training train --config configs/default.json \
  --tuning partial --trainable-modules encoder.layer4
```

JSON에서는 `tuning`, `trainable_modules`를 설정합니다.
Classifier-only에서는 backbone parameter와 BatchNorm running statistics가 유지됩니다.
partial에서는 선택한 submodule 안의 모든 parameter가 학습되며 그 안의 BatchNorm/dropout도 train입니다.
존재하지 않는 module 경로는 오류를 냅니다. optimizer에는 `requires_grad=True` parameter만 포함합니다.

## Imbalance / Evaluation / Checkpoint

`--imbalance none`은 일반 CrossEntropyLoss + shuffled train loader입니다.
`--imbalance loss`는 **train CSV만** 이용한 `N / (C * count[class])` class weight를 사용합니다.
`--imbalance sampler`는 inverse-frequency weight의 WeightedRandomSampler를 train에만 적용합니다.
선택은 하나만 사용하여 loss weight와 sampler를 동시에 중복 적용하지 않습니다.
val/test에는 sampler나 augmentation을 적용하지 않습니다. balanced 옵션에서 train에 없는 class는 오류입니다.
`loss` 옵션의 val/test loss는 동일한 train-derived weight를 사용하며 metric 계산은 원래 분포 그대로입니다.

Accuracy, macro/weighted Precision·Recall·F1, class-wise precision/recall/F1/support를 제공합니다.
분모가 0인 class의 metric은 0으로 처리하며 macro에는 모든 설정 class를 포함합니다.
confusion matrix는 **행 = 실제 label, 열 = 예측 label**이며 `class_order`도 함께 저장합니다.

`Trainer.fit(train_loader, val_loader)`는 test loader를 받지 않습니다.
매 epoch validation metric으로 best model을 선택하고, 완료 후 best checkpoint를 복원합니다.
CLI `train`은 그 뒤에 test를 **최종 1회** 평가합니다.
기본 선택은 macro F1이며 `--selection-metric accuracy` 또는 `weighted_f1`도 지원합니다.
동률이면 먼저 저장된 epoch를 유지합니다.

모든 branch에서 동일한 출력 directory와 파일 형식을 사용합니다:

```text
outputs/<model_name>/<experiment_id>/
├── config.json          # CLI overrides, actual preprocessing/transforms, environment, Git, split hashes
├── metrics.csv          # epoch metrics, learning rate, elapsed time
├── summary.json         # shared flat performance/resource keys; unavailable values = null
├── best_model.pt        # best validation checkpoint (alias of existing best.pt)
├── best.pt / last.pt    # existing checkpoint names preserved
├── history.json         # detailed epoch train/validation metrics
├── test_metrics.json    # final test metrics, class-wise metrics, confusion matrix
├── class_metrics.csv    # class, precision, recall, f1, support (test)
├── predictions.csv      # every test filename, GT, prediction, confidence and per-class probability
├── learning_curves.png  # loss / accuracy / validation macro F1
├── class_f1.png
├── confusion_matrix.png
├── class_distribution.png
├── misclassified_examples/
│   ├── example_000.png  # GT, prediction, softmax confidence; evaluation crop view
│   └── examples.csv
├── preprocessing.json
├── data_summary.json
└── smoke_report.json    # smoke command only
```

`metrics.csv`의 열은 `epoch, train_loss, train_accuracy, val_loss, val_accuracy,
val_macro_f1, val_weighted_f1, learning_rate, epoch_time_sec`로 고정됩니다.
Accuracy/F1은 0–1 범위입니다. Class 순서는 config.classes이며 macro F1에는 해당 split에
없는 class도 포함하고 0으로 처리합니다. `summary.json`의 validation 값은 선택된 best epoch 값입니다.

`summary.json`은 `model_name, feature_dim, fine_tuning_mode, best_epoch, val_accuracy,
val_macro_f1, test_accuracy, test_macro_f1, test_weighted_f1, total_parameters,
trainable_parameters, total_training_time_sec, average_epoch_time_sec,
inference_time_per_image, images_per_second, peak_gpu_memory_mb, seed`와
`checkpoint_size_mb, git_branch, git_commit_hash, git_dirty, experiment_id` 등을 항상 기록합니다.
Git을 사용할 수 없으면 Git 값은 null, CPU이면 peak_gpu_memory_mb는 null입니다.

`epoch_time_sec`은 train + validation의 wall time으로, CUDA에서는 앞뒤에 synchronize합니다.
전체 학습 시간은 epoch 시간의 합, 평균은 epoch 수로 나눈 값입니다. Checkpoint·그래프 저장,
best 복원, test 시간은 제외합니다. Parameter 수는 backbone + head의 고유 parameter tensor를
기준으로 계산하며 buffer는 제외합니다. Peak GPU memory는 학습 시작 시 reset한
`max_memory_allocated`이며 train/validation의 모델·optimizer·activation 메모리를 포함합니다.
Inference는 첫 test batch에서 기본 2회 warmup 후 모든 test batch의 forward만 측정한
초/이미지이며, DataLoader와 host/device transfer는 제외합니다. 실제 batch size에서의 처리량입니다.

그래프는 headless matplotlib(Agg)로 저장합니다. 오분류 예시는 test 순서에서 처음 나온
최대 20개이며 `--max-misclassified-examples 0`으로 끌 수 있습니다. 정규화를 되돌린 평가
crop 이미지에 GT/예측/softmax confidence를 표시하며 원본 파일은 수정하지 않습니다.
별도 `evaluate` 실행에서는 학습 history가 없으므로 학습 시간/validation 값은 null이고
learning_curves.png는 생성하지 않습니다. `train`과 `smoke`는 전체 결과물을 생성합니다.

checkpoint는 backbone + head state_dict, optimizer state, epoch, selection score,
config, class mapping, feature_dim, effective preprocessing을 포함합니다.
atomic replacement로 저장하고, loading 시 class mapping / feature_dim / preprocessing과
state_dict shape를 검사합니다. optimizer 복원 시 optimizer 종류와 parameter 이름/순서도 검사합니다.
새 checkpoint format은 v2이고 이전 v1도 읽을 수 있습니다.
checkpoint에 모델 소스코드는 포함되지 않으므로 같은 factory가 필요합니다.

```python
from animal_training.checkpoint import load_checkpoint

payload = load_checkpoint(
    "runs/baseline/last.pt", model,
    class_to_idx=data.class_to_idx, preprocessing=data.preprocessing,
    optimizer=optimizer, device="cpu",
)
```

optimizer 복원은 지원하지만 CLI에는 epoch/RNG/DataLoader 상태까지 복구하는 resume 명령은 없습니다.
실험 재현을 위해 모델 생성 전 Python/NumPy/PyTorch와 worker/generator seed를 설정합니다.
모델 초기화 후 다시 seed를 설정하여 backbone parameter 수에 따른 augmentation RNG 차이를 제거합니다.
각 split은 독립된 DataLoader generator를 사용합니다. 공통 기본은 deterministic algorithms와
cuDNN deterministic 활성화, benchmark 비활성화입니다. 지원하지 않는 결정적 연산은 오류로
알려주며 필요하면 `--no-deterministic`으로 변경하고 해당 설정을 결과에 남길 수 있습니다.
`config.json`에는 train/val/test 각각의 ordered filename/label + 이미지 content SHA256 및
annotation CSV SHA256을 기록합니다. 팀 비교 전 이 값과 전처리, batch size, seed, worker 수,
device 환경을 확인하면 서로 다른 split이나 데이터 변경을 구분할 수 있습니다.
서로 다른 hardware 또는 비결정적인 GPU 연산까지 bitwise 동일함을 보장하지는 않습니다.

## 실제 데이터 Smoke Test

```bash
# pretrained weights / 외부 network 없이 실행
python -m animal_training smoke --data-root ../dataset --device cpu
ANIMAL_DATA_ROOT=../dataset python -m unittest discover -s tests -v
```

smoke는 **실제 dataset** + feature dimension **17**인 DummyBackbone을 사용합니다.
기본 1 epoch, train 2 batches (64 images), validation 159장 전체,
best checkpoint 복원 후 test 157장 전체를 평가합니다.
batch float32/long dtype, `[B,3,224,224] → [B,17] → [B,8]`, finite loss,
backward, classifier update, frozen backbone 보존, metrics, model/optimizer checkpoint 복원을 assertion으로 확인합니다.
Dummy는 random model이며 그 accuracy/F1은 실제 pretrained baseline 성능을 의미하지 않습니다.
전체 결과는 `outputs/dummy/<experiment_id>/smoke_report.json`에 기록됩니다.

짧은 학습만 확인하려면 `--max-train-batches 1`, 다른 native D를 확인하려면
`--backbone-kwargs '{"feature_dim": 53}'`로 변경할 수 있습니다.
validation/test의 전체 평가는 유지됩니다.

결과 기록 확장 후 **19개 테스트가 모두 통과**했습니다. 실제 데이터에서 native D=17,
worker 2개, frozen backbone으로 CPU(32×32 override) 및 auto CUDA(기본 224×224) smoke를
실행하고, 64장 학습 / 159장 validation / 157장 final test와 모든 공통 결과물을 확인했습니다.
CUDA_VISIBLE_DEVICES를 비운 환경에서 auto CPU fallback도 통과했으며, 같은 CPU 설정과
seed의 두 실행에서 train/validation/test metric이 정확히 일치했습니다.
CPU GPU memory 값은 null, CUDA peak memory는 약 83.39 MiB로 기록되었습니다.
Git branch/commit 기록, 17/53 feature dimension 결과 schema, validation best epoch 선택·복원,
seeded worker/augmentation, 그래프/오분류, comparison CSV와 lightweight 수집도 검증했습니다.

## Git 저장소와 코드 검증

### Branch 간 결과 수집과 비교

모델 담당자는 기존 `module:create_backbone` factory와 `feature_dim`, `Preprocessing`을 제공하면 됩니다.
ResNet-18/50, EfficientNet-B0, ConvNeXt-Tiny, ViT-B/16, Swin-T 모두 `[B,3,H,W] → [B,D]`
계약을 유지하고 공통 head/Trainer/metric/reporting 코드는 공유합니다. 비교 실행 시에는
`--model-name resnet18` / `resnet50` / `efficientnet_b0` / `convnext_tiny` / `vit_b_16` / `swin_t`
처럼 팀에서 정한 이름을 사용하고, factory가 로딩하는 weight variant는 backbone_kwargs에 명시합니다.
224×224, frozen backbone, CrossEntropyLoss, Adam 1e-3, batch 32, 10 epoch, seed 42가
공통 reference입니다. 모델별 size/normalization 차이는 Preprocessing metadata와 저장 config로 추적합니다.

`train`의 기본 실행은 10회이며, seed 42–51을 순차 실행하고 평균·표준편차와 통합 보고서를 생성합니다.
`multi-seed`는 같은 동작을 하는 명시적 별칭입니다. 단일 실행은 `train --single-seed --seed 42`로 선택합니다.
각 seed를 별도 프로세스에서 시작해 pretrained backbone, classifier, optimizer와 RNG를 독립 초기화합니다.
동일한 split, 전처리, 공통 설정을 사용하며 각 seed의 validation으로 best checkpoint를 선택한 뒤
test를 최종 평가합니다. Test 결과로 seed를 고르지 않고 모든 seed의 결과를 집계합니다.

```bash
python -m animal_training train --config configs/default.json \
  --data-root ../dataset --backbone team_backbones.my_model:create_backbone \
  --model-name my_model --group-id reference_10seeds

# 원하는 seed 목록, 반복 횟수, 시작 seed를 변경할 수 있습니다.
# --seeds가 있으면 그 목록이 --num-runs보다 우선합니다.
python -m animal_training train --config configs/default.json \
  --data-root ../dataset --backbone team_backbones.my_model:create_backbone \
  --model-name my_model --seeds 42 43 44 --group-id three_seeds

# 같은 명령에 --resume을 추가하면 완료 seed를 건너뜁니다.
python -m animal_training train --config configs/default.json \
  --data-root ../dataset --backbone team_backbones.my_model:create_backbone \
  --model-name my_model --group-id reference_10seeds --resume
```

`--seed 100 --num-runs 10`이면 100–109를 사용합니다. 모든 모델에 같은 seed 목록을 사용합니다.
`--single-seed`에서는 group 옵션 대신 `--seed`, `--experiment-id`를 사용합니다. `smoke`는 계속 단일 실행입니다.
`--epochs`, `--batch-size` 등의 기존 CLI override도 지원합니다. 기존 group은 기본 덮어쓰지 않습니다.
Resume은 원래 seed 목록·설정·Git commit이 일치해야 하며, 중단된 실행은 보존한 뒤 처음부터 재시작합니다.
Epoch/RNG 중간 상태부터 이어 학습하는 기능은 아닙니다.

```text
outputs/<model_name>/<group_id>/
├── seed_42/ ... seed_51/          # original complete single-run artifacts + predictions.csv
├── logs/                         # seed logs
├── manifest.json                 # pending/running/completed/failed states
├── base_config.json
├── multi_seed_summary.json       # mean/std/min/max/n for performance and cost
├── seed_results.csv              # one row per seed, including best epoch
├── metrics_aggregate.csv          # epoch mean/std/n
├── class_metrics_aggregate.csv    # class precision/recall/F1 mean/std
├── misclassification_frequency.csv # errors per test image across all seeds
├── confusion_matrix_mean.csv / confusion_matrix_std.csv
├── seed_performance.png / performance_distribution.png
├── learning_curves_aggregate.png # mean curves with ±1 SD bands
├── class_f1_aggregate.png         # mean F1 with SD error bars
├── confusion_matrix_mean.png / confusion_matrix_normalized.png
├── class_distribution.png / efficiency.png
└── report.html                   # overview, seed/class tables, graphs and CSV links
```

Standard deviation is sample SD (`ddof=1`). With one completed seed, SD is null rather than zero.
Unavailable values, including CPU GPU memory, remain null with n=0. Performance CSV/JSON values are
0–1, while plots/HTML show percentages. Aggregate confusion matrices average independent runs;
they do not ensemble models. Image error frequency is measured on the same test filenames/labels.
Aggregation rejects changed config, preprocessing, data hash, environment or code across seeds.

```bash
# Regenerate reports from saved files, without retraining or loading checkpoints.
python -m animal_training.multiseed --aggregate outputs/my_model/reference_10seeds

# An interrupted group's completed seeds can be reported explicitly as partial.
python -m animal_training.multiseed --aggregate outputs/my_model/reference_10seeds --allow-partial

# Compare model groups using means/SDs; incomplete groups are excluded.
python -m animal_training.compare --roots outputs --grouped \
  --output reports/model_comparison_10seeds.csv --export-dir reports/seed_groups
```

Group exports collect only JSON/CSV and exclude checkpoints/images. The original comparison mode
still writes one row per experiment and now includes a Seed column. Partial reports explicitly state
completed/expected counts; they are never presented as ten complete experiments.

### 보고서 전용 폴더와 자동 ZIP

학습과 최종 평가가 끝나면 모델별 보고서 폴더와 ZIP을 **자동 생성**합니다.
`train`, `train --single-seed`, `evaluate`에 모두 적용됩니다. `--output-dir`를 변경하면
보고서도 같은 output root 아래에 생성됩니다.

```text
outputs/
├── <model_name>/<experiment_id>/     # original training artifacts
├── <model_name>_output/
│   └── <experiment_id>/             # portable report materials
│       ├── README.md / report_bundle.json
│       ├── report.html               # multi-seed overview
│       ├── multi_seed_summary.json / seed_results.csv
│       ├── metrics_aggregate.csv / class_metrics_aggregate.csv
│       ├── *.png / *.csv / *.json
│       └── seed_<seed>/              # individual reports, predictions, annotated errors
└── <model_name>_output.zip            # automatically updated with the latest experiment
```

단일 실행에서는 같은 위치에 `summary.json`, `metrics.csv`, `class_metrics.csv`,
그래프와 `misclassified_examples/`가 저장됩니다. 보고서 폴더/ZIP에는 checkpoint,
worker config, 학습 로그, 중단된 시도가 포함되지 않습니다. ZIP에는
`<model_name>_output/<experiment_id>/` 구조가 유지되며, 압축을 풀면 외부 데이터나
checkpoint 없이 HTML의 그래프와 CSV 링크를 열 수 있습니다.
실험 ID별로 저장하므로 이전 실험과 다른 실행의 보고서가 섞이지 않습니다.
ZIP은 output root 바로 아래에 저장하며, ViT의 기본 경로는 `outputs/ViT_output.zip`입니다.
같은 모델의 다음 실험이 완료되면 ZIP은 최신 결과로 갱신하고, 이전 실험 폴더는 유지합니다.
원본과 보고서 복사본을 함께 비교해도 같은 실험을 두 번 집계하지 않습니다.

기존 결과도 다시 학습하지 않고 보고서 폴더와 ZIP으로 수집할 수 있습니다.

```bash
python -m animal_training.report_bundle outputs/my_model/reference_10seeds
python -m animal_training.compare --roots outputs/my_model_output --grouped \
  --output reports/model_comparison.csv
```

학습 중 validation으로 best checkpoint를 선택하고 test에서 평가하는 기존 동작은 유지합니다.
보고서와 ZIP은 원본 학습 폴더와 별도로 공유할 수 있습니다.

```bash
# 모든 branch에서 모은 outputs 또는 lightweight 결과 폴더를 읽습니다.
python -m animal_training.compare \
  --roots outputs \
  --output reports/comparison.csv \
  --export-dir reports/experiments

# 여러 branch의 결과 위치를 직접 함께 지정할 수도 있습니다.
python -m animal_training.compare --roots /path/to/resnet/results /path/to/vit/results
```

모델 코드를 import하거나 checkpoint를 로딩하지 않고 summary.json만 읽습니다.
각 experiment를 하나의 행으로 기록하며 요청된 Model / Test Accuracy / Macro F1 / Weighted F1 /
Training Time / Total Parameters / Trainable Parameters / Peak GPU Memory와 실험·Git 식별자를 제공합니다.
시간 단위는 초, GPU 메모리는 MiB, metric은 0–1입니다. null은 CSV에서 빈 칸으로 남깁니다.
Smoke 결과는 기본 제외하며 검증용으로는 `--include-smoke`를 사용할 수 있습니다.
`--export-dir`에는 summary/config/metrics/class_metrics/preprocessing/data_summary만 복사합니다.
이미지와 checkpoint는 복사하지 않습니다. `outputs/`, `runs/`, checkpoint, cache, 임시 파일은
Git에서 제외하고 `reports/`의 가벼운 JSON/CSV는 팀이 선택해서 커밋·공유할 수 있습니다.

이번 결과 기록 확장 검증은 CPU/GPU의 실제 데이터 smoke와 별도의 synthetic fixture를 사용합니다.
두 feature dimension의 공통 결과 schema, best epoch와 validation 결과 일치, worker 0/2에서
backbone 초기화 크기와 무관한 데이터 순서·augmentation, non-Git 환경, ID 충돌 방지 및
lightweight 비교/수집을 자동 테스트합니다.

코드만 clone한 환경에서도 작은 임시 이미지/CSV fixture를 이용한 unit test를 실행할 수 있습니다.
실제 dataset이 없으면 실제 데이터 전용 테스트 2개만 skip합니다.
외부 경로의 실제 dataset을 사용하려면 아래처럼 지정합니다.

```bash
ANIMAL_DATA_ROOT=/path/to/dataset python -m unittest discover -s tests -v
python -m animal_training smoke --data-root /path/to/dataset --device cpu
```

dataset, 학습 결과 `outputs/`와 `runs/`, weight 파일 `.pt/.pth`, notebook cache와 `.env`는
`.gitignore`에서 제외합니다. 이 코드 업로드에는 이미지나 학습 checkpoint를 포함하지 않습니다.
이미 저장소에서 추적 중인 파일은 `.gitignore`만으로 추적이 해제되지 않습니다.
dataset은 팀이 정한 별도 공유 경로에 두고 `--data-root`로 연결할 수 있습니다.

설정 검증은 비어 있는 class 목록, 소수 input size/epoch, NaN/Inf learning rate와 잘못된 seed를
학습 전에 거부합니다. loss는 raw logits를 받으며 평균 reduction을 사용합니다.
