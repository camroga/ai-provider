from pathlib import Path

import pytest
import torch

from api.infrastructure.defect_detector import DefectDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
PRUNED_WEIGHTS = REPO_ROOT / "models" / "pruning" / "pruned_model_40.pth"


def _has_real_checkpoint() -> bool:
    """A git-lfs pointer on a fresh clone is ~134 bytes; real weights are 165 MB."""
    return PRUNED_WEIGHTS.exists() and PRUNED_WEIGHTS.stat().st_size > 1024


def test_load_rejects_mismatched_state_dict(tmp_path):
    """A state dict that does not match the Faster R-CNN graph fails loudly."""
    weights = tmp_path / "wrong.pth"
    torch.save({"model.backbone.body.conv1.weight_orig": torch.zeros(2, 3)}, weights)

    with pytest.raises(RuntimeError):
        DefectDetector.from_checkpoint(weights, "cpu")


@pytest.mark.skipif(
    not _has_real_checkpoint(),
    reason="pruned checkpoint not fetched locally (run `git lfs pull`)",
)
def test_pruned_checkpoint_loads_and_keeps_pruned_weights():
    model = DefectDetector.from_checkpoint(PRUNED_WEIGHTS, "cpu")

    assert isinstance(model, DefectDetector)
    assert model.training is False
    assert all(not p.requires_grad for p in model.parameters())
    # 7 classes = background + 6 NEU-DET defects.
    assert model.model.roi_heads.box_predictor.cls_score.weight.shape == (7, 1024)

    state = model.state_dict()
    floating = [tensor for tensor in state.values() if tensor.is_floating_point()]
    zeros = sum(int((tensor == 0).sum().item()) for tensor in floating)
    total = sum(tensor.numel() for tensor in floating)
    # 40% global unstructured pruning applied to Conv2d/Linear weights.
    assert 0.35 < zeros / total < 0.45

    # Forward smoke test: a 64x64 tensor is padded to min_size=800 by
    # GeneralizedRCNNTransform, so this exercises the real graph (a refactor
    # that breaks the self.model nesting would fail here).
    with torch.inference_mode():
        (detections,) = model([torch.zeros(3, 64, 64)])
    assert set(detections) == {"boxes", "labels", "scores"}
    assert detections["boxes"].requires_grad is False
