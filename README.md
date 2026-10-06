# 동물 이미지 분류 공통 Training Framework

이 프로젝트는 dataset, DataLoader, classification head, 학습, 평가, checkpoint를 제공합니다.
**실제 pretrained architecture/weight 로딩은 모델 담당 팀원이 구현합니다.**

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
새 환경에서는 `requirements.txt`의 의존성을 설치하고 torch/torchvision의 CPU/CUDA 조합을 맞춥니다.
JSON config보다 CLI override가 우선입니다. 경로는 명령 실행 directory 기준입니다.

`configs/default.json`의 기본 factory는 `team_backbones.resnet18:create_backbone`입니다.
**이 모듈은 모델 담당자가 제공해야 하며, 현재 구현에 ResNet-18은 포함되지 않습니다.**
factory는 `pretrained=True`를 받아 ImageNet pretrained weight를 로딩하고,
224 × 224 preprocessing metadata를 제공해야 기본 baseline이 완성됩니다.
미구현 모듈로 학습을 실행하면 모델 추가 방법을 안내하는 오류를 내며 Dummy로 대체하지 않습니다.

팀 모델 추가 후:

```bash
python -m animal_training train --config configs/default.json

python -m animal_training train \
  --backbone team_backbones.my_model:create_backbone \
  --backbone-kwargs '{"pretrained": true}' \
  --batch-size 16 --epochs 20 --learning-rate 0.0001 \
  --output-dir runs/my_model

# 저장된 설정과 동일한 factory/전처리를 사용해 최종 test 재평가
python -m animal_training evaluate \
  --config runs/my_model/config.json \
  --checkpoint runs/my_model/best.pt \
  --output-dir runs/my_model/re_evaluation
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

출력 directory:

```text
config.json          # effective config, including CLI overrides
preprocessing.json   # effective transforms metadata
data_summary.json    # split sizes / class counts
history.json         # epoch-wise train and validation metrics
best.pt              # highest validation metric
last.pt              # last epoch
test_metrics.json    # best checkpoint's final test metrics
smoke_report.json    # smoke command only
```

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
서로 다른 hardware 또는 비결정적인 GPU 연산까지 bitwise 동일함을 보장하지는 않습니다.

## 실제 데이터 Smoke Test

```bash
# pretrained weights / 외부 network 없이 실행
python -m animal_training smoke --device cpu
python -m unittest discover -s tests -v
```

smoke는 **실제 dataset** + feature dimension **17**인 DummyBackbone을 사용합니다.
기본 1 epoch, train 2 batches (64 images), validation 159장 전체,
best checkpoint 복원 후 test 157장 전체를 평가합니다.
batch float32/long dtype, `[B,3,224,224] → [B,17] → [B,8]`, finite loss,
backward, classifier update, frozen backbone 보존, metrics, model/optimizer checkpoint 복원을 assertion으로 확인합니다.
Dummy는 random model이며 그 accuracy/F1은 실제 pretrained baseline 성능을 의미하지 않습니다.
전체 결과는 `runs/smoke/smoke_report.json`에 기록됩니다.

짧은 학습만 확인하려면 `--max-train-batches 1`, 다른 native D를 확인하려면
`--backbone-kwargs '{"feature_dim": 53}'`로 변경할 수 있습니다.
validation/test의 전체 평가는 유지됩니다.

구현 후 CPU 검증 결과: **smoke passed**, train loss `2.1533285`,
64장 학습 / 159장 validation / 157장 final test를 처리했습니다.
native D=17에서 모든 forward/loss/backward/metric/checkpoint assertion이 통과했습니다.
코드 검토 후 회귀 테스트 **16개**가 통과했습니다. 테스트에는 frozen BatchNorm 보존,
partial/full fine-tuning, 가변 feature dimension, 알려진 confusion matrix,
weighted loss 집계, CSV 오류 검출, validation best epoch 복원, optimizer 호환성,
잘못된 config 거부와 이전 checkpoint format 복원이 포함됩니다.
CUDA에서도 native D=53, full fine-tuning, weighted loss, worker 2개,
64 × 64 input size override로 같은 실제 데이터 smoke test가 통과했습니다.

## Git 저장소와 코드 검증

코드만 clone한 환경에서도 작은 임시 이미지/CSV fixture를 이용한 unit test를 실행할 수 있습니다.
실제 dataset이 없으면 실제 데이터 전용 테스트 2개만 skip합니다.
외부 경로의 실제 dataset을 사용하려면 아래처럼 지정합니다.

```bash
ANIMAL_DATA_ROOT=/path/to/dataset python -m unittest discover -s tests -v
python -m animal_training smoke --data-root /path/to/dataset --device cpu
```

dataset, 학습 결과 `runs/`, weight 파일 `.pt/.pth`, notebook cache와 `.env`는
`.gitignore`에서 제외합니다. 이 코드 업로드에는 이미지나 학습 checkpoint를 포함하지 않습니다.
이미 저장소에서 추적 중인 파일은 `.gitignore`만으로 추적이 해제되지 않습니다.
dataset은 팀이 정한 별도 공유 경로에 두고 `--data-root`로 연결할 수 있습니다.

설정 검증은 비어 있는 class 목록, 소수 input size/epoch, NaN/Inf learning rate와 잘못된 seed를
학습 전에 거부합니다. loss는 raw logits를 받으며 평균 reduction을 사용합니다.
