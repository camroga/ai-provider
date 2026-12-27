"""Pruned torchvision Faster R-CNN defect detector, wrapped as an ``nn.Module``."""

from pathlib import Path

import torch
from torch import nn
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# Background (0) + the six NEU-DET defect classes (1-6).
NUM_CLASSES = 7


class DefectDetector(nn.Module):
    """
    Surface-defect detector backed by a pruned Faster R-CNN (ResNet-50 FPN).

    The torchvision graph is held as ``self.model`` so the training/checkpoint
    state-dict keys (``model.*``) load as-is with ``strict=True`` — no prefix
    rewriting. Use :meth:`from_checkpoint` to get an eval-mode instance with
    the trained weights; calling the instance forwards straight to the graph
    and returns the usual torchvision per-image ``boxes``/``labels``/``scores``.
    """

    def __init__(self) -> None:
        super().__init__()
        graph = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        in_features = graph.roi_heads.box_predictor.cls_score.in_features
        graph.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
        self.model = graph

    @classmethod
    def from_checkpoint(
        cls, weights_path: Path | str, device: str = "cpu"
    ) -> "DefectDetector":
        """Build the detector, load its ``model.*`` state dict, and return it on ``device`` in eval mode with grads frozen."""
        detector = cls()
        # weights_only=True: the checkpoint is a plain tensor state dict, not pickled code.
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        detector.load_state_dict(state_dict, strict=True)
        # Inference-only artifact: freeze grads so a caller that forgets
        # inference_mode/no_grad cannot build an autograd graph. A fine-tuning
        # path would have to call requires_grad_(True) explicitly.
        detector.requires_grad_(False)
        return detector.to(device).eval()

    def forward(
        self,
        images: list[torch.Tensor],
        targets: list[dict[str, torch.Tensor]] | None = None,
    ) -> list[dict[str, torch.Tensor]] | dict[str, torch.Tensor]:
        return self.model(images, targets)
