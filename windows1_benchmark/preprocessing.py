"""Training-ready image and bounding-box preprocessing for Unified KYC.

The functions are framework-independent. ``preprocess_sample`` returns a
NumPy CHW float32 tensor that can be converted with ``torch.from_numpy`` in a
PyTorch training environment.
"""

from __future__ import annotations

import io
import math
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass(frozen=True)
class PreprocessConfig:
    min_size: int = 512
    max_size: int = 768
    stride: int = 32
    rotation_degrees: float = 5.0
    rotation_probability: float = 0.30
    brightness_contrast_probability: float = 0.40
    blur_probability: float = 0.15
    jpeg_probability: float = 0.20


def coco_xywh_to_xyxy(boxes: list[list[float]] | np.ndarray) -> np.ndarray:
    array = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    array[:, 2] += array[:, 0]
    array[:, 3] += array[:, 1]
    return array


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    boxes[:, (0, 2)] = np.clip(boxes[:, (0, 2)], 0, width)
    boxes[:, (1, 3)] = np.clip(boxes[:, (1, 3)], 0, height)
    keep = (boxes[:, 2] - boxes[:, 0] >= 1.0) & (boxes[:, 3] - boxes[:, 1] >= 1.0)
    return boxes[keep], keep


def rotate_image_and_boxes(
    image: Image.Image,
    boxes: np.ndarray,
    angle_degrees: float,
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    width, height = image.size
    rotated = image.rotate(
        angle_degrees,
        resample=Image.Resampling.BILINEAR,
        expand=False,
        fillcolor=(255, 255, 255),
    )
    if len(boxes) == 0:
        return rotated, boxes.copy(), np.ones(0, dtype=bool)

    center_x, center_y = width / 2.0, height / 2.0
    radians = math.radians(angle_degrees)
    cosine, sine = math.cos(radians), math.sin(radians)
    corners = np.stack(
        [
            boxes[:, [0, 1]],
            boxes[:, [2, 1]],
            boxes[:, [2, 3]],
            boxes[:, [0, 3]],
        ],
        axis=1,
    )
    dx = corners[:, :, 0] - center_x
    dy = corners[:, :, 1] - center_y
    rotated_x = center_x + cosine * dx + sine * dy
    rotated_y = center_y - sine * dx + cosine * dy
    enclosing = np.stack(
        [
            np.min(rotated_x, axis=1),
            np.min(rotated_y, axis=1),
            np.max(rotated_x, axis=1),
            np.max(rotated_y, axis=1),
        ],
        axis=1,
    )
    clipped, keep = clip_boxes(enclosing, width, height)
    return rotated, clipped, keep


def photometric_augment(image: Image.Image, rng: random.Random, config: PreprocessConfig) -> Image.Image:
    if rng.random() < config.brightness_contrast_probability:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.80, 1.20))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.80, 1.20))
    if rng.random() < config.blur_probability:
        image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 1.2)))
    if rng.random() < config.jpeg_probability:
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=rng.randint(55, 90))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            image = compressed.convert("RGB")
    return image


def resize_and_pad(
    image: Image.Image,
    boxes: np.ndarray,
    config: PreprocessConfig,
) -> tuple[Image.Image, np.ndarray, dict]:
    width, height = image.size
    scale = min(config.min_size / min(width, height), config.max_size / max(width, height))
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    resized = image.resize((resized_width, resized_height), Image.Resampling.BILINEAR)
    resized_boxes = boxes.copy() * scale

    padded_width = int(math.ceil(resized_width / config.stride) * config.stride)
    padded_height = int(math.ceil(resized_height / config.stride) * config.stride)
    canvas = Image.new("RGB", (padded_width, padded_height), (255, 255, 255))
    canvas.paste(resized, (0, 0))
    metadata = {
        "original_size": [height, width],
        "resized_size": [resized_height, resized_width],
        "padded_size": [padded_height, padded_width],
        "processed_size": [padded_height, padded_width],
        "scale": scale,
    }
    return canvas, resized_boxes, metadata


def normalize_to_chw(image: Image.Image) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(array, (2, 0, 1)).astype(np.float32, copy=False)


def to_chw_zero_one(image: Image.Image) -> np.ndarray:
    """Convert RGB PIL data to an unnormalized float32 tensor for torchvision detectors."""
    array = np.asarray(image, dtype=np.float32) / 255.0
    return np.transpose(array, (2, 0, 1)).astype(np.float32, copy=False)


def preprocess_for_torchvision_detection(
    image: Image.Image,
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    *,
    training: bool,
    rng: random.Random | None = None,
    config: PreprocessConfig = PreprocessConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Augment only; FCOS will resize, pad, and ImageNet-normalize internally."""
    image = image.convert("RGB")
    boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4).copy()
    labels = np.asarray(labels, dtype=np.int64).reshape(-1).copy()
    if len(boxes) != len(labels):
        raise ValueError("boxes and labels must have the same length")
    rng = rng or random.Random()
    if training:
        if rng.random() < config.rotation_probability:
            image, boxes, keep = rotate_image_and_boxes(
                image, boxes, rng.uniform(-config.rotation_degrees, config.rotation_degrees)
            )
            labels = labels[keep]
        image = photometric_augment(image, rng, config)
    boxes, keep = clip_boxes(boxes, image.width, image.height)
    labels = labels[keep]
    metadata = {
        "original_size": [image.height, image.width],
        "processed_size": [image.height, image.width],
        "scale": 1.0,
    }
    return to_chw_zero_one(image), boxes, labels, metadata


def preprocess_sample(
    image: Image.Image,
    boxes_xyxy: np.ndarray,
    labels: np.ndarray,
    *,
    training: bool,
    rng: random.Random | None = None,
    config: PreprocessConfig = PreprocessConfig(),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Preprocess one image and keep labels synchronized with valid boxes."""
    image = image.convert("RGB")
    boxes = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4).copy()
    labels = np.asarray(labels, dtype=np.int64).reshape(-1).copy()
    if len(boxes) != len(labels):
        raise ValueError("boxes and labels must have the same length")
    rng = rng or random.Random()

    if training:
        if rng.random() < config.rotation_probability:
            image, boxes, keep = rotate_image_and_boxes(
                image, boxes, rng.uniform(-config.rotation_degrees, config.rotation_degrees)
            )
            labels = labels[keep]
        image = photometric_augment(image, rng, config)

    image, boxes, metadata = resize_and_pad(image, boxes, config)
    boxes, keep = clip_boxes(boxes, image.width, image.height)
    labels = labels[keep]
    tensor = normalize_to_chw(image)
    return tensor, boxes, labels, metadata
