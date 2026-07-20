from __future__ import annotations

from collections import OrderedDict
from typing import Any

import timm
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.detection import FCOS, FasterRCNN, RetinaNet
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import FeaturePyramidNetwork, MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import LastLevelP6P7


class SharedTimmFPN(nn.Module):
    out_channels = 128

    def __init__(self, model_name: str, detector: str, pretrained: bool = True):
        super().__init__()
        self.body = timm.create_model(model_name, pretrained=pretrained, features_only=True)
        channels = self.body.feature_info.channels()[-3:]
        self.first = len(self.body.feature_info.channels()) - 3
        extra = LastLevelP6P7(self.out_channels, self.out_channels) if detector in {"fcos", "retinanet"} else None
        self.fpn = FeaturePyramidNetwork(channels, self.out_channels, extra_blocks=extra)
        self.document_classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(channels[-1], 2)
        )
        self.document_logits = None

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        features = self.body(x)[-3:]
        self.document_logits = self.document_classifier(features[-1])
        return self.fpn(OrderedDict((str(i), value) for i, value in enumerate(features)))


class UnifiedBenchmarkModel(nn.Module):
    def __init__(self, detector_name: str, backbone_name: str, pretrained: bool, min_size: int, max_size: int,
                 score_threshold: float, loss_config: dict):
        super().__init__()
        self.loss_config = loss_config
        self.classification_loss_weight = float(loss_config["weight"])
        backbone = SharedTimmFPN(backbone_name, detector_name, pretrained)
        common = dict(min_size=min_size, max_size=max_size, image_mean=[0.485, 0.456, 0.406],
                      image_std=[0.229, 0.224, 0.225])
        # IDs 1..5 match the submitted COCO schema; ID 1 (sign) may be filtered.
        if detector_name == "fcos":
            self.detector = FCOS(backbone, num_classes=6, score_thresh=score_threshold, **common)
        elif detector_name == "retinanet":
            self.detector = RetinaNet(backbone, num_classes=6, score_thresh=score_threshold, **common)
        elif detector_name == "fasterrcnn":
            anchors = AnchorGenerator(sizes=((16,), (32,), (64,)), aspect_ratios=((0.2, 0.5, 1.0, 2.0, 5.0),) * 3)
            roi = MultiScaleRoIAlign(featmap_names=["0", "1", "2"], output_size=7, sampling_ratio=2)
            self.detector = FasterRCNN(backbone, num_classes=6, rpn_anchor_generator=anchors,
                                      box_roi_pool=roi, box_score_thresh=score_threshold, **common)
        else:
            raise ValueError(detector_name)

    @property
    def backbone(self):
        return self.detector.backbone

    def forward(self, images, targets=None):
        detection_targets = None
        if targets is not None:
            detection_targets = [{k: t[k] for k in ("boxes", "labels", "image_id", "area", "iscrowd")} for t in targets]
        if self.training:
            losses = self.detector(images, detection_targets)
            logits = self.backbone.document_logits
            doc_targets = torch.stack([t["document_class"] for t in targets]).to(logits.device)
            loss_type = self.loss_config["type"]
            if loss_type == "cross_entropy":
                doc_loss = F.cross_entropy(logits, doc_targets)
            elif loss_type == "label_smoothing":
                doc_loss = F.cross_entropy(logits, doc_targets, label_smoothing=float(self.loss_config.get("label_smoothing", 0.05)))
            elif loss_type == "focal":
                ce = F.cross_entropy(logits, doc_targets, reduction="none")
                pt = torch.exp(-ce)
                doc_loss = (((1.0 - pt) ** float(self.loss_config.get("gamma", 2.0))) * ce).mean()
            else:
                raise ValueError(loss_type)
            losses["loss_document"] = doc_loss
            losses["loss_total"] = sum(v for k, v in losses.items() if k != "loss_document") + self.classification_loss_weight * doc_loss
            return losses
        outputs = self.detector(images)
        probabilities = torch.softmax(self.backbone.document_logits, dim=1)
        for output, probability in zip(outputs, probabilities):
            output["document_probabilities"] = probability
            output["document_prediction"] = probability.argmax()
            output["document_confidence"] = probability.max()
        return outputs
