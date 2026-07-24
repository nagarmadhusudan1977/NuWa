from __future__ import annotations

from dashboard.backend.config_builder import build_config_dict, validate_config


def test_dashboard_config_validator_accepts_core_ofp_choices() -> None:
    cfg = build_config_dict(
        experiment_name="dashboard_core_choices",
        model_name="deit_tiny_patch16_224",
        dataset_root="data/fixtures/imagenet/imagenet-mini",
        ofp_sampling="max",
        ofp_mlp_target="proportion",
        ofp_w2_strategy="compensate",
    )

    assert validate_config(cfg) == []


def test_dashboard_config_validator_rejects_unregistered_ofp_choices() -> None:
    cfg = build_config_dict(
        experiment_name="dashboard_bad_choices",
        model_name="deit_tiny_patch16_224",
        dataset_root="data/fixtures/imagenet/imagenet-mini",
        ofp_sampling="max_norm",
        ofp_mlp_target="not_registered",
        ofp_w2_strategy="identity",
    )

    errors = validate_config(cfg)

    assert any("Unknown OFP sampling strategy: max_norm" in error for error in errors)
    assert any("Unknown OFP MLP target allocation: not_registered" in error for error in errors)
    assert any("Unknown OFP W2 strategy: identity" in error for error in errors)
