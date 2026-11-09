"""torchvision ResNet-50 feature extractor (ImageNet pretrained).

공통 프레임워크(animal_training)의 Backbone 규격에 맞춘 ResNet-50입니다.
이 파일은 이미지에서 2048차원 feature를 뽑는 역할만 하고,
8개 동물 클래스로 분류하는 Linear head는 AnimalClassifier가 뒤에 붙입니다.

사용: --backbone team_backbones.resnet50:create_backbone
"""

import torch
from torch import nn
from torchvision.models import ResNet50_Weights, resnet50

from animal_training.backbone import Backbone, Preprocessing


class ResNet50Backbone(Backbone):
    def __init__(self, pretrained: bool = True, weights: str = "IMAGENET1K_V1"):
        super().__init__()
        if type(pretrained) is not bool:
            raise ValueError("pretrained must be a boolean")
        if not isinstance(weights, str) or weights not in ResNet50_Weights.__members__:
            raise ValueError(f"Unknown ResNet-50 weights: {weights!r}")
        # 기본값 IMAGENET1K_V1은 ResNet-18 baseline과 같은 학습 방식·전처리로 만든 weight라
        # 두 모델을 같은 조건에서 비교할 수 있습니다. IMAGENET1K_V2는 ImageNet 정확도가
        # 더 높지만 전처리(resize 232)가 달라집니다.
        selected_weights = ResNet50_Weights[weights]

        # pretrained=True면 선택한 weight를 내려받아 사용합니다.
        # False면 랜덤 초기화 상태로 시작합니다(네트워크 없이 구조만 확인할 때).
        encoder = resnet50(weights=selected_weights if pretrained else None)

        # 프레임워크가 Linear(feature_dim, num_classes)를 만들 때 읽는 값입니다.
        # ResNet-50의 마지막 fc 입력 차원인 2048이 됩니다(ResNet-18은 512).
        self.feature_dim = encoder.fc.in_features

        # ImageNet 1000개 클래스용 fc를 아무 일도 하지 않는 층으로 바꿉니다.
        # 이렇게 하면 forward 결과가 분류 점수가 아니라 feature vector가 됩니다.
        encoder.fc = nn.Identity()
        self.encoder = encoder

        # 입력 전처리 정보는 선택한 weight가 학습된 조건에서 그대로 가져옵니다.
        # V1: resize 256 -> center crop 224, V2: resize 232 -> center crop 224.
        transform = selected_weights.transforms()
        crop_size = tuple(transform.crop_size)
        if len(crop_size) == 1:
            crop_size = crop_size * 2
        resize_size = tuple(transform.resize_size)
        resize_size = resize_size[0] if len(resize_size) == 1 else resize_size
        self.preprocessing = Preprocessing(
            input_size=crop_size, resize_size=resize_size,
            mean=tuple(transform.mean), std=tuple(transform.std),
            interpolation=transform.interpolation.value,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # 입력: 전처리가 끝난 [B, 3, 224, 224]
        # 출력: [B, 2048]. avgpool과 flatten은 torchvision ResNet 안에서 이미 처리됩니다.
        return self.encoder(images)


def create_backbone(pretrained: bool = True, weights: str = "IMAGENET1K_V1"):
    # 프레임워크가 "모듈:함수" 문자열로 불러 호출하는 factory입니다.
    # configs/resnet50.json의 backbone_kwargs가 이 함수의 인자로 전달됩니다.
    return ResNet50Backbone(pretrained=pretrained, weights=weights)
