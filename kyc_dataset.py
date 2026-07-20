"""PyTorch Dataset and DataLoader construction for Unified KYC COCO data."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from preprocessing import (
    PreprocessConfig,
    coco_xywh_to_xyxy,
    preprocess_for_torchvision_detection,
    preprocess_sample,
)


SPLITS = ("train", "valid", "test")


class UnifiedKYCDataset(Dataset):
    """Return one normalized image tensor and its two-task targets."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        training: bool | None = None,
        seed: int = 42,
        preprocess_config: PreprocessConfig = PreprocessConfig(),
        model_handles_preprocessing: bool = True,
        field_id_map: dict[int, int] | None = None,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.root = Path(root).resolve()
        self.split = split
        self.split_root = self.root / split
        self.training = split == "train" if training is None else training
        self.seed = seed
        self.epoch = 0
        self.preprocess_config = preprocess_config
        self.model_handles_preprocessing = model_handles_preprocessing
        self.field_id_map = field_id_map

        annotation_path = self.split_root / "_annotations.coco.json"
        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
        self.categories = {int(item["id"]): item["name"] for item in coco["categories"]}
        self.images = sorted(coco["images"], key=lambda item: int(item["id"]))
        self.annotations_by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for annotation in coco["annotations"]:
            self.annotations_by_image[int(annotation["image_id"])].append(annotation)

        for image in self.images:
            path = self.split_root / image["file_name"]
            if not path.is_file():
                raise FileNotFoundError(f"Missing image referenced by dataset: {path}")

    def __len__(self) -> int:
        return len(self.images)

    def set_epoch(self, epoch: int) -> None:
        """Change deterministic train augmentation between epochs."""
        self.epoch = int(epoch)

    @property
    def document_labels(self) -> list[int]:
        return [int(image["document_class"]) for image in self.images]

    def _sample_rng(self, index: int) -> random.Random:
        # Independent of worker scheduling and stable across runs.
        return random.Random(self.seed + self.epoch * len(self) + index)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, dict[str, Any]]:
        image_record = self.images[index]
        image_id = int(image_record["id"])
        path = self.split_root / image_record["file_name"]
        annotations = self.annotations_by_image.get(image_id, [])
        if self.field_id_map is not None:
            annotations = [item for item in annotations if int(item["category_id"]) in self.field_id_map]

        boxes = coco_xywh_to_xyxy([item["bbox"] for item in annotations])
        labels = np.asarray(
            [
                self.field_id_map[int(item["category_id"])]
                if self.field_id_map is not None
                else int(item["category_id"])
                for item in annotations
            ],
            dtype=np.int64,
        )
        with Image.open(path) as source:
            image = source.convert("RGB")
            preprocess = (
                preprocess_for_torchvision_detection
                if self.model_handles_preprocessing
                else preprocess_sample
            )
            tensor, boxes, labels, metadata = preprocess(
                image,
                boxes,
                labels,
                training=self.training,
                rng=self._sample_rng(index),
                config=self.preprocess_config,
            )

        boxes_tensor = torch.from_numpy(np.ascontiguousarray(boxes)).to(torch.float32)
        labels_tensor = torch.from_numpy(np.ascontiguousarray(labels)).to(torch.int64)
        areas = (boxes_tensor[:, 2] - boxes_tensor[:, 0]) * (boxes_tensor[:, 3] - boxes_tensor[:, 1])
        target: dict[str, Any] = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor(image_id, dtype=torch.int64),
            "area": areas,
            "iscrowd": torch.zeros(len(boxes_tensor), dtype=torch.int64),
            "document_class": torch.tensor(int(image_record["document_class"]), dtype=torch.int64),
            "document_class_name": image_record["document_class_name"],
            "original_size": torch.tensor(metadata["original_size"], dtype=torch.int64),
            "processed_size": torch.tensor(metadata["processed_size"], dtype=torch.int64),
            "scale": torch.tensor(metadata["scale"], dtype=torch.float32),
            "file_name": image_record["file_name"],
            "path": str(path),
        }
        return torch.from_numpy(np.ascontiguousarray(tensor)), target


def detection_collate_fn(
    batch: list[tuple[torch.Tensor, dict[str, Any]]],
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    images, targets = zip(*batch)
    return list(images), list(targets)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_document_balanced_sampler(dataset: UnifiedKYCDataset, seed: int) -> WeightedRandomSampler:
    counts = Counter(dataset.document_labels)
    weights = torch.tensor([1.0 / counts[label] for label in dataset.document_labels], dtype=torch.double)
    generator = torch.Generator().manual_seed(seed)
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True, generator=generator)


def build_dataloaders(
    root: str | Path,
    *,
    train_batch_size: int = 4,
    eval_batch_size: int = 4,
    num_workers: int = 0,
    seed: int = 42,
    balance_document_classes: bool = True,
    preprocess_config: PreprocessConfig = PreprocessConfig(),
    model_handles_preprocessing: bool = True,
    field_id_map: dict[int, int] | None = None,
) -> dict[str, DataLoader]:
    datasets = {
        split: UnifiedKYCDataset(
            root,
            split,
            training=split == "train",
            seed=seed,
            preprocess_config=preprocess_config,
            model_handles_preprocessing=model_handles_preprocessing,
            field_id_map=field_id_map,
        )
        for split in SPLITS
    }
    train_sampler = make_document_balanced_sampler(datasets["train"], seed) if balance_document_classes else None
    generator = torch.Generator().manual_seed(seed)
    common = {
        "num_workers": num_workers,
        "collate_fn": detection_collate_fn,
        "worker_init_fn": seed_worker,
        "persistent_workers": num_workers > 0,
    }
    return {
        "train": DataLoader(
            datasets["train"],
            batch_size=train_batch_size,
            sampler=train_sampler,
            shuffle=train_sampler is None,
            generator=generator,
            **common,
        ),
        "valid": DataLoader(
            datasets["valid"], batch_size=eval_batch_size, shuffle=False, **common
        ),
        "test": DataLoader(
            datasets["test"], batch_size=eval_batch_size, shuffle=False, **common
        ),
    }
