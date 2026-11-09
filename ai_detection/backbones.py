"""Detector feature adapters. No missing weights silently fall back to ImageNet."""
import hashlib
from pathlib import Path
import torch
from torch import nn
from animal_training.backbone import Backbone, Preprocessing


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_weights(path, expected_sha256):
    if not path or not expected_sha256:
        raise ValueError('Detector checkpoint and SHA256 are required; run weights inspection first')
    actual = digest(path)
    if actual != expected_sha256:
        raise ValueError(f'Checkpoint SHA256 mismatch: {actual}')
    payload = torch.load(path, map_location='cpu', weights_only=True)
    state = payload.get('model_state_dict', payload.get('state_dict', payload))
    if not isinstance(state, dict) or not all(isinstance(v, torch.Tensor) for v in state.values()):
        raise ValueError('Expected a tensor state_dict')
    normalized = {}
    for key, value in state.items():
        while key.startswith(('module.', '_orig_mod.')):
            key = key.split('.', 1)[1]
        if key in normalized:
            raise ValueError('Checkpoint wrapper removal creates duplicate keys')
        normalized[key] = value
    return normalized


class SDXLBackbone(Backbone):
    def __init__(self, checkpoint=None, sha256=None, pretrained=True):
        super().__init__()
        from torchvision.models import resnet50
        self.encoder = resnet50(weights=None)
        # Reconstruct and validate the entire published classifier before removing it.
        self.encoder.fc = nn.Sequential(nn.Dropout(.3), nn.Linear(2048, 512),
                                        nn.BatchNorm1d(512), nn.ReLU(inplace=True),
                                        nn.Dropout(.15), nn.Linear(512, 2))
        if pretrained:
            state = load_weights(checkpoint, sha256)
            if not state or not all(k.startswith('backbone.') for k in state):
                raise ValueError('Expected SDXLDetector backbone.* keys from published best.pth')
            self.encoder.load_state_dict({k.removeprefix('backbone.'): v for k, v in state.items()}, strict=True)
        self.encoder.fc = nn.Identity()
        self.feature_dim = 2048
        self.preprocessing = Preprocessing()
        self.provenance = {'source': 'https://huggingface.co/ash12321/sdxl-detector-resnet50',
                           'source_revision': '7cf3d3c882abbe51719835bce13fc37e9189d4ba',
                           'sha256': sha256, 'feature': 'avgpool.flatten, before entire fc',
                           'seen': {'sdxl': 'seen' if sha256 == '0b331ec7c34b7c4deacfe4d0ba0d2abdf87e18316b7348848f0be23eb21ef1c4' else 'unconfirmed', 'sd14': 'unconfirmed', 'flux': 'unconfirmed'},
                           'seen_evidence': 'Published SDXL-only fake training data; seen applies only to the verified release digest'}

    def forward(self, x):
        return self.encoder(x)


class DRCTBackbone(Backbone):
    def __init__(self, checkpoint=None, sha256=None, pretrained=True):
        super().__init__()
        import timm
        # Official ContrastiveModels uses a learned 1024-wide embedding and fc(1024,2).
        self.encoder = timm.create_model('convnext_base', pretrained=False, num_classes=1024)
        detector = nn.Module()
        detector.model = self.encoder
        detector.fc = nn.Linear(1024, 2)
        if pretrained:
            detector.load_state_dict(load_weights(checkpoint, sha256), strict=True)
        self.feature_dim = 1024
        self.preprocessing = Preprocessing()
        self.provenance = {'source': 'https://github.com/beibuwandeluori/DRCT',
                           'source_revision': '01aa7d0b6de903cf3208801f8f6b469edffbc762',
                           'sha256': sha256, 'feature': 'ContrastiveModels.extract_feature, before fc',
                           'weights_source_url': 'https://modelscope.cn/datasets/BokingChen/DRCT-2M/resolve/ba2d7a24fa10a4731ffdc0dcea1ed99bcefc5ec9/pretrained.zip',
                           'weights_archive_member': 'pretrained/DRCT-2M/sdv14/convnext_base_in22k_224_drct_amp_crop/14_acc0.9996.pth',
                           'seen': {'sd14': 'seen' if sha256 == 'd3de0fe494bf345cb165334741cc2bc18bed62c3b858bc090ee406bd41d13861' else 'unconfirmed', 'sdxl': 'unconfirmed', 'flux': 'unconfirmed'},
                           'seen_evidence': 'Verified official sdv14 release digest; official training uses SD1.4'}

    def forward(self, x):
        return self.encoder(x)


class CLIPBackbone(Backbone):
    def __init__(self, pretrained=True, download_root=None):
        super().__init__()
        import clip
        if pretrained:
            model, _ = clip.load('ViT-L/14', device='cpu', jit=False, download_root=download_root)
            self.encoder = model.visual.float()
        else:
            from clip.model import VisionTransformer
            self.encoder = VisionTransformer(224, 14, 1024, 24, 16, 768).float()
        self.feature_dim = 768
        self.preprocessing = Preprocessing(mean=(.48145466, .4578275, .40821073),
                                            std=(.26862954, .26130258, .27577711), interpolation='bicubic')
        self.provenance = {'source': 'https://github.com/openai/CLIP',
                           'source_revision': 'd05afc436d78f1c48dc0dbf8e5980a9d471f35f6',
                           'weights_url': clip.clip._MODELS['ViT-L/14'],
                           'weights_sha256': clip.clip._MODELS['ViT-L/14'].split('/')[-2],
                           'feature': 'visual projection, no additional L2 normalization', 'seen': None}

    def forward(self, x):
        return self.encoder(x).float()


def sdxl(pretrained=True, **kwargs):
    return SDXLBackbone(pretrained=pretrained, **kwargs)


def drct(pretrained=True, **kwargs):
    return DRCTBackbone(pretrained=pretrained, **kwargs)


def clip_vitl14(pretrained=True, **kwargs):
    return CLIPBackbone(pretrained=pretrained, **kwargs)
