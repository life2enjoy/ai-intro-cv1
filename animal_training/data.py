"""Read the repository's actual annotation.csv / split label.csv layout."""

import csv
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .backbone import Preprocessing
from .config import CLASSES, Config


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class AnimalDataset(Dataset):
    def __init__(self, root: str | Path, split: str, transform=None, classes=CLASSES):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val or test")
        self.root = Path(root)
        self.split = split
        self.image_dir = self.root / split
        self.csv_path = self.root / "annotation.csv" if split == "train" else self.image_dir / "label.csv"
        self.class_to_idx = {name: i for i, name in enumerate(classes)}
        if len(self.class_to_idx) != len(classes):
            raise ValueError("Class names must be unique")
        self.transform = transform
        with self.csv_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not {"filename", "label"}.issubset(reader.fieldnames or []):
                raise ValueError(f"{self.csv_path} requires filename,label columns")
            self.records = list(reader)
        if not self.records:
            raise ValueError(f"Empty split: {split}")
        seen = set()
        self.labels = []
        for row in self.records:
            name, label = row["filename"], row["label"]
            if not name or Path(name).name != name or name in {".", ".."}:
                raise ValueError(f"Expected a plain image filename in {self.csv_path}: {name!r}")
            if name in seen:
                raise ValueError(f"Duplicate filename in {self.csv_path}: {name}")
            seen.add(name)
            if label not in self.class_to_idx:
                raise ValueError(f"Unknown label {label!r} in {self.csv_path}")
            if not (self.image_dir / name).is_file():
                raise FileNotFoundError(self.image_dir / name)
            self.labels.append(self.class_to_idx[label])
        images = {p.name for p in self.image_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
        unlisted = images - seen
        if unlisted:
            raise ValueError(f"Images without CSV labels in {split}: {sorted(unlisted)[:5]}")
        counts = Counter(self.labels)
        self.class_counts = {name: counts[index] for name, index in self.class_to_idx.items()}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        with Image.open(self.image_dir / self.records[index]["filename"]) as image:
            image = image.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, torch.tensor(self.labels[index], dtype=torch.long)


def read_splits(root, classes=CLASSES, split_transforms=None):
    split_transforms = split_transforms or {}
    datasets = {split: AnimalDataset(root, split, split_transforms.get(split), classes)
                for split in ("train", "val", "test")}
    seen = set()
    for split, dataset in datasets.items():
        names = {row["filename"] for row in dataset.records}
        if seen & names:
            raise ValueError(f"Filename overlap across splits: {split}: {sorted(seen & names)[:5]}")
        seen.update(names)
    return datasets


def resolve_preprocessing(spec: Preprocessing, input_size=None):
    # An explicit CLI/config size overrides both training crop and eval resize.
    return spec if input_size is None else replace(spec, input_size=tuple(input_size),
                                                  resize_size=tuple(input_size))


def build_transforms(spec: Preprocessing):
    interpolation = {"bilinear": InterpolationMode.BILINEAR,
                     "bicubic": InterpolationMode.BICUBIC,
                     "nearest": InterpolationMode.NEAREST}[spec.interpolation]
    normalize = [transforms.ToTensor(), transforms.Normalize(spec.mean, spec.std)]
    train = transforms.Compose([
        transforms.RandomResizedCrop(spec.input_size, interpolation=interpolation, antialias=True),
        transforms.RandomHorizontalFlip(), *normalize,
    ])
    resize = spec.resize_size if spec.resize_size is not None else spec.input_size
    evaluation = transforms.Compose([
        transforms.Resize(resize, interpolation=interpolation, antialias=True),
        transforms.CenterCrop(spec.input_size), *normalize,
    ])
    return {"train": train, "val": evaluation, "test": evaluation}


def inverse_frequency_weights(dataset: AnimalDataset):
    counts = torch.tensor(list(dataset.class_counts.values()), dtype=torch.float32)
    if torch.any(counts == 0):
        raise ValueError("Balanced loss/sampling requires at least one training image per class")
    return len(dataset) / (len(counts) * counts)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class DataBundle:
    datasets: dict[str, AnimalDataset]
    loaders: dict[str, DataLoader]
    preprocessing: Preprocessing
    loss_weights: torch.Tensor | None

    @property
    def class_to_idx(self):
        return self.datasets["train"].class_to_idx

    def summary(self):
        return {split: {"size": len(dataset), "class_counts": dataset.class_counts}
                for split, dataset in self.datasets.items()}


def build_dataloaders(config: Config, preprocessing: Preprocessing):
    spec = resolve_preprocessing(preprocessing, config.input_size)
    datasets = read_splits(config.data_root, config.classes, build_transforms(spec))
    weights = inverse_frequency_weights(datasets["train"]) if config.imbalance != "none" else None
    loaders = {}
    for offset, (split, dataset) in enumerate(datasets.items()):
        generator = torch.Generator().manual_seed(config.seed + offset)
        sampler = None
        if split == "train" and config.imbalance == "sampler":
            sample_weights = weights[torch.tensor(dataset.labels)]
            sampler = WeightedRandomSampler(sample_weights, len(dataset), replacement=True,
                                            generator=generator)
        loaders[split] = DataLoader(
            dataset, batch_size=config.batch_size,
            shuffle=split == "train" and sampler is None, sampler=sampler,
            num_workers=config.num_workers, worker_init_fn=seed_worker, generator=generator,
            pin_memory=config.device.startswith("cuda") or (config.device == "auto" and torch.cuda.is_available()),
            drop_last=False,
        )
    return DataBundle(datasets, loaders, spec, weights if config.imbalance == "loss" else None)
