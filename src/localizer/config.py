"""Typed configuration schemas, layered deep-merge loading, and snapshot export."""

from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    seed: int = Field(ge=0)
    deterministic: bool = True
    artifact_root: str = Field(min_length=1)


class DataConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest_path: str = Field(min_length=1)
    image_root: str = Field(min_length=1)
    num_classes: int = Field(gt=0)
    image_size: int = Field(gt=0)
    resize_policy: Literal["letterbox", "direct"] = "letterbox"
    pad_value: int = Field(default=114, ge=0, le=255)
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)
    batch_size: int = Field(gt=0)
    grad_accum_steps: int = Field(default=1, ge=1)
    num_workers: int = Field(default=2, ge=0)

    @field_validator("image_size")
    @classmethod
    def validate_divisible_by_32(cls, value: int) -> int:
        if value % 32 != 0:
            raise ValueError(f"image_size must be divisible by 32, got {value}.")
        return value

    @field_validator("std")
    @classmethod
    def validate_positive_std(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(channel <= 0.0 for channel in value):
            raise ValueError("All channel std values must be strictly positive.")
        return value


class AugmentationBranchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hflip_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    scale_limit: float = Field(default=0.0, ge=0.0, le=0.5)
    shift_limit: float = Field(default=0.0, ge=0.0, le=0.5)
    crop_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    min_crop_visibility: float = Field(default=0.7, gt=0.0, le=1.0)
    brightness_contrast_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    brightness_limit: float = Field(default=0.0, ge=0.0, le=0.5)
    contrast_limit: float = Field(default=0.0, ge=0.0, le=0.5)
    blur_prob: float = Field(default=0.0, ge=0.0, le=1.0)
    coarse_dropout_prob: float = Field(default=0.0, ge=0.0, le=1.0)


class AugmentationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    train: AugmentationBranchConfig
    val: AugmentationBranchConfig

    @model_validator(mode="after")
    def validate_val_is_deterministic(self) -> "AugmentationConfig":
        stochastic_fields = (
            "hflip_prob",
            "scale_limit",
            "shift_limit",
            "crop_prob",
            "brightness_contrast_prob",
            "brightness_limit",
            "contrast_limit",
            "blur_prob",
            "coarse_dropout_prob",
        )
        enabled = [name for name in stochastic_fields if getattr(self.val, name) > 0.0]
        if enabled:
            raise ValueError(
                f"Validation augmentations must be disabled; found non-zero fields: {enabled}"
            )
        return self


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backbone: str = Field(min_length=1)
    pretrained: bool = True
    box_format: Literal["cxcywh", "xyxy"] = "cxcywh"
    head_hidden_dim: int = Field(gt=0)
    dropout: float = Field(ge=0.0, lt=1.0)


class LossConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cls_loss_type: Literal["cross_entropy"] = "cross_entropy"
    label_smoothing: float = Field(ge=0.0, lt=1.0)
    loc_loss_type: Literal["smooth_l1", "giou", "ciou"] = "smooth_l1"
    loc_loss_weight: float = Field(gt=0.0)


class TrainingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage1_epochs: int = Field(ge=0)
    stage2_epochs: int = Field(ge=0)
    backbone_lr: float = Field(gt=0.0)
    head_lr: float = Field(gt=0.0)
    weight_decay: float = Field(ge=0.0)
    warmup_ratio: float = Field(ge=0.0, lt=1.0)
    grad_clip_norm: float = Field(gt=0.0)
    amp: bool = True
    early_stopping_patience: int = Field(ge=1)
    checkpoint_metric: Literal[
        "val_joint_acc_50",
        "val_joint_acc_75",
        "val_miou",
        "val_top1_acc",
    ] = "val_joint_acc_50"

    @model_validator(mode="after")
    def validate_schedule_and_lrs(self) -> "TrainingConfig":
        if self.stage1_epochs + self.stage2_epochs == 0:
            raise ValueError("Total training epochs (stage1 + stage2) must be at least 1.")
        if self.backbone_lr > self.head_lr:
            raise ValueError(
                f"backbone_lr ({self.backbone_lr}) must be <= head_lr ({self.head_lr})."
            )
        return self


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment: ExperimentConfig
    data: DataConfig
    augmentations: AugmentationConfig
    model: ModelConfig
    loss: LossConfig
    training: TrainingConfig


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two nested dictionaries without mutating either input."""
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _read_yaml(path: str | Path) -> dict[str, Any]:
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Config file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {file_path}")
    return loaded


def load_config(
    base_path: str | Path,
    override_path: str | Path | None = None,
    *,
    image_root: str | Path | None = None,
    manifest_path: str | Path | None = None,
    artifact_root: str | Path | None = None,
) -> ProjectConfig:
    """Load base YAML, deep-merge optional experiment override, apply runtime paths, validate."""
    raw = _read_yaml(base_path)
    if override_path is not None:
        raw = deep_merge(raw, _read_yaml(override_path))

    if image_root is not None:
        raw.setdefault("data", {})["image_root"] = str(image_root)
    if manifest_path is not None:
        raw.setdefault("data", {})["manifest_path"] = str(manifest_path)
    if artifact_root is not None:
        raw.setdefault("experiment", {})["artifact_root"] = str(artifact_root)

    return ProjectConfig.model_validate(raw)


def save_frozen_config(config: ProjectConfig, output_path: str | Path) -> Path:
    """Write a fully resolved, validated configuration snapshot to disk."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.model_dump(mode="json"), handle, sort_keys=False)
    return target
