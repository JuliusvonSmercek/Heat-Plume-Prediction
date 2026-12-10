"""Shared helpers for pipeline smoke tests."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_pipeline(config) -> None:
    """Execute AppConfig.pipeline the same way as ``python -m pt_lgcnn``."""
    from pt_lgcnn.__main__ import _run_action, set_seed
    from pt_lgcnn.utils.utils_args import save_yaml

    set_seed(config.run_configuration.seed)
    run_dir = config.paths.results / config.run_configuration.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(config.model_dump(), run_dir / "config.yaml")

    for action in config.run_configuration.pipeline:
        for key, value in action.items():
            _run_action(config, key, value)
