"""Automated unit tests for Stage 1 configuration loading and fail-fast guardrails."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from localizer.config import deep_merge, load_config, save_frozen_config

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_CONFIG_PATH = REPO_ROOT / "configs" / "base.yaml"


def _write_override(tmp_path: Path, payload: dict) -> Path:
    override_file = tmp_path / "override.yaml"
    with override_file.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(payload, handle)
    return override_file


def test_load_base_config_defaults() -> None:
    cfg = load_config(BASE_CONFIG_PATH)

    assert cfg.data.num_classes == 200
    assert cfg.data.image_size == 384
    assert cfg.data.resize_policy == "letterbox"
    assert cfg.loss.loc_loss_type == "smooth_l1"
    assert cfg.training.checkpoint_metric == "val_joint_acc_50"
    assert cfg.augmentations.val.hflip_prob == 0.0


def test_deep_merge_preserves_sibling_keys(tmp_path: Path) -> None:
    override_path = _write_override(
        tmp_path,
        {"loss": {"loc_loss_type": "ciou"}, "experiment": {"name": "exp03_ciou"}},
    )
    cfg = load_config(BASE_CONFIG_PATH, override_path)

    assert cfg.experiment.name == "exp03_ciou"
    assert cfg.experiment.seed == 42  # Sibling preserved
    assert cfg.loss.loc_loss_type == "ciou"
    assert cfg.loss.loc_loss_weight == 5.0  # Sibling preserved
    assert cfg.loss.label_smoothing == 0.05  # Sibling preserved


def test_runtime_path_overrides_for_colab(tmp_path: Path) -> None:
    cfg = load_config(
        BASE_CONFIG_PATH,
        image_root=tmp_path / "local_ssd_images",
        manifest_path=tmp_path / "drive_manifest.csv",
        artifact_root=tmp_path / "drive_artifacts",
    )

    assert cfg.data.image_root.endswith("local_ssd_images")
    assert cfg.data.manifest_path.endswith("drive_manifest.csv")
    assert cfg.experiment.artifact_root.endswith("drive_artifacts")


def test_save_and_reload_frozen_snapshot(tmp_path: Path) -> None:
    cfg = load_config(BASE_CONFIG_PATH)
    snapshot_path = save_frozen_config(cfg, tmp_path / "run_01" / "frozen_config.yaml")

    assert snapshot_path.is_file()
    reloaded = load_config(snapshot_path)
    assert reloaded == cfg


def test_rejects_unknown_typo_key(tmp_path: Path) -> None:
    override_path = _write_override(tmp_path, {"data": {"batsh_size": 32}})
    with pytest.raises(ValidationError):
        load_config(BASE_CONFIG_PATH, override_path)


def test_rejects_non_positive_loss_weight(tmp_path: Path) -> None:
    override_path = _write_override(tmp_path, {"loss": {"loc_loss_weight": -1.0}})
    with pytest.raises(ValidationError):
        load_config(BASE_CONFIG_PATH, override_path)


def test_rejects_image_size_not_divisible_by_32(tmp_path: Path) -> None:
    override_path = _write_override(tmp_path, {"data": {"image_size": 300}})
    with pytest.raises(ValidationError):
        load_config(BASE_CONFIG_PATH, override_path)


def test_rejects_backbone_lr_higher_than_head_lr(tmp_path: Path) -> None:
    override_path = _write_override(
        tmp_path,
        {"training": {"backbone_lr": 0.001, "head_lr": 0.0005}},
    )
    with pytest.raises(ValidationError):
        load_config(BASE_CONFIG_PATH, override_path)


def test_rejects_random_augmentation_in_val_split(tmp_path: Path) -> None:
    override_path = _write_override(
        tmp_path,
        {"augmentations": {"val": {"hflip_prob": 0.5}}},
    )
    with pytest.raises(ValidationError):
        load_config(BASE_CONFIG_PATH, override_path)


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"x": 1, "y": 2}}
    override = {"a": {"y": 99}}
    merged = deep_merge(base, override)

    assert merged == {"a": {"x": 1, "y": 99}}
    assert base == {"a": {"x": 1, "y": 2}}
