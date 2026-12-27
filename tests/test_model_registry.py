from pathlib import Path

import pytest

from api.infrastructure import model_registry as registry_module
from api.infrastructure.model_registry import ModelRegistry

POINTER = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:3e8fbaf0000000000000000000000000000000000000000000000000000000\n"
    "size 165831321\n"
)


def test_defect_detector_rejects_lfs_pointer(tmp_path, monkeypatch):
    """A fresh clone's LFS pointer fails with the `git lfs pull` hint, not a torch error."""
    pointer = tmp_path / "pruned_model_40.pth"
    pointer.write_text(POINTER)
    monkeypatch.setattr(registry_module, "_DEFECT_DETECTOR_PATH", pointer)

    with pytest.raises(RuntimeError, match="git lfs pull"):
        ModelRegistry().get_defect_detector()


def test_defect_detector_rejects_lfs_pointer_header_over_size_limit(
    tmp_path, monkeypatch
):
    """The header check still catches a pointer padded past the size limit."""
    padded = tmp_path / "pruned_model_40.pth"
    padded.write_bytes(POINTER.encode() + b"\0" * 2048)
    monkeypatch.setattr(registry_module, "_DEFECT_DETECTOR_PATH", padded)

    with pytest.raises(RuntimeError, match="git lfs pull"):
        ModelRegistry().get_defect_detector()


def test_defect_detector_rejects_truncated_download(tmp_path, monkeypatch):
    """A partially fetched small file is caught by the size check."""
    truncated = tmp_path / "pruned_model_40.pth"
    truncated.write_bytes(b"\x00" * 512)
    monkeypatch.setattr(registry_module, "_DEFECT_DETECTOR_PATH", truncated)

    with pytest.raises(RuntimeError, match="git lfs pull"):
        ModelRegistry().get_defect_detector()
