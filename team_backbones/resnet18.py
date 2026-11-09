"""torchvision ResNet-18 feature extractor (ImageNet pretrained).

공통 프레임워크(animal_training)의 Backbone 규격에 맞춘 ResNet-18입니다.
이 파일은 이미지에서 512차원 feature를 뽑는 역할만 하고,
8개 동물 클래스로 분류하는 Linear head는 AnimalClassifier가 뒤에 붙입니다.

사용: --backbone team_backbones.resnet18:create_backbone
"""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from animal_training.backbone import Backbone, Preprocessing


class ResNet18Backbone(Backbone):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        # pretrained=True면 ImageNet으로 학습된 weight를 내려받아 사용합니다.
        # False면 랜덤 초기화 상태로 시작합니다(네트워크 없이 구조만 확인할 때).
        encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)

        # 프레임워크가 Linear(feature_dim, num_classes)를 만들 때 읽는 값입니다.
        # ResNet-18의 마지막 fc 입력 차원인 512가 됩니다.
        self.feature_dim = encoder.fc.in_features

        # ImageNet 1000개 클래스용 fc를 아무 일도 하지 않는 층으로 바꿉니다.
        # 이렇게 하면 forward 결과가 분류 점수가 아니라 feature vector가 됩니다.
        encoder.fc = nn.Identity()
        self.encoder = encoder

        # 입력 전처리 정보입니다. Preprocessing의 기본값이 IMAGENET1K_V1 weight가
        # 학습된 조건과 같아서 그대로 씁니다:
        # resize 256 -> center crop 224, bilinear, ImageNet mean/std.
        self.preprocessing = Preprocessing()

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # 입력: 전처리가 끝난 [B, 3, 224, 224]
        # 출력: [B, 512]. avgpool과 flatten은 torchvision ResNet 안에서 이미 처리됩니다.
        return self.encoder(images)


def create_backbone(pretrained: bool = True):
    # 프레임워크가 "모듈:함수" 문자열로 불러 호출하는 factory입니다.
    # configs/default.json의 backbone_kwargs가 이 함수의 인자로 전달됩니다.
    return ResNet18Backbone(pretrained)
