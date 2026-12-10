import argparse
import logging
import os
import platform
import random
import shutil
import time
from datetime import datetime
from typing import Any

from pt_lgcnn.config.yaml_parser import parse_config
from pt_lgcnn.stage1 import main as stage1
from pt_lgcnn.stage2 import main as stage2
from pt_lgcnn.stage3 import main as stage3
from pt_lgcnn.utils import logging as log  # noqa: F401
from pt_lgcnn.utils.utils_args import save_yaml

import numpy as np
import torch
import yaml


def clean_target(config: Any, target: str) -> None:
    """Remove the results of a stage. ``results-stage1`` removes only the folder of the current ``velocity_source``
    (solver or cnn): the other method and the ambient velocity cache are kept."""
    stage_dir = config.paths.results / config.run_configuration.run_name / target.removeprefix("results-")
    if target == "results-stage1":
        source = config.run_configuration.velocity_source
        if source == "truth":
            return
        stage_dir = stage_dir / source
    if stage_dir.exists():
        shutil.rmtree(stage_dir)


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_gpu(config: Any) -> str | None:
    """Make only the YAML ``cuda:N`` visible; it becomes ``cuda:0``. Must run before the first CUDA call
    (importing torch is fine). Returns the physical device for timing.yaml."""
    device = str(config.run_configuration.device)
    if not device.startswith("cuda"):
        return None
    gpu = device.partition(":")[2] or "0"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    config.run_configuration.device = "cuda:0"
    return f"cuda:{gpu}"


def main() -> None:
    """Run the PT-LGCNN pipeline from a YAML config.

    ``run_configuration.pipeline`` is an ordered list of actions. Each entry is one of:
    ``clean``, ``stage1`` (velocity with the wells: Darcy solver or U-Net), ``stage2`` (RWPT thermal prior),
    or ``stage3`` (temperature CNN). Actions run strictly in listed order; a config may
    include the full sequence or only isolated stages (e.g. only ``stage2: train``). Mode ``train`` processes train + val,
    ``test`` only the test split, in every stage.
    """
    parser = argparse.ArgumentParser(description="Run the application with a specific configuration.")
    parser.add_argument("config_path", type=str, help="Path to the .yaml configuration file")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    args = parser.parse_args()

    t_start = time.perf_counter()
    config: Any = parse_config(args.config_path)

    run_dir = config.paths.results / config.run_configuration.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log_level = logging.DEBUG if args.verbose else logging.INFO
    log_path = run_dir / f"log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    log.configure_logging(log_path=log_path, level=log_level)
    log.info(f"Logging to {log_path}")

    physical_device = select_gpu(config)
    set_seed(config.run_configuration.seed)
    log.info(f"Using device: {physical_device or config.run_configuration.device}")

    shutil.copy(args.config_path, run_dir / "config.yaml")  # verbatim, comments kept
    save_yaml(config.model_dump(mode="json"), run_dir / "config_resolved.yaml")  # includes + defaults filled in

    log.info(f"Run: {config.run_configuration.run_name}, Dataset: {config.run_configuration.dataset}")

    stages: dict[str, float] = {}
    sync = str(config.run_configuration.device).startswith("cuda") and torch.cuda.is_available()
    try:
        for action in config.run_configuration.pipeline:
            for key, value in action.items():
                t0 = time.perf_counter()
                _run_action(config, key, value)
                if sync:
                    torch.cuda.synchronize()
                if key != "clean":
                    stages[f"{key}_{value}"] = round(time.perf_counter() - t0, 3)
    finally:
        timing_path = run_dir / "timing.yaml"
        report = _timing_report(config, args.config_path, stages, time.perf_counter() - t_start, physical_device)
        timing_path.write_text(yaml.safe_dump(report, sort_keys=False), encoding="utf-8")
        log.info(f"Timing written to {timing_path}: {stages}")


STAGES = {"stage1": stage1, "stage2": stage2, "stage3": stage3}


def _run_action(config: Any, key: str, value: str) -> None:
    if key == "clean":
        log.info(f"Cleaning target: {value}")
        clean_target(config, value)
    else:
        log.info(f"Executing {key} in mode: {value}")
        STAGES[key].run(config, value)


def _timing_report(
    config: Any, config_path: str, stages: dict[str, float], total_s: float, physical_device: str | None = None
) -> dict[str, Any]:
    """timing.yaml: run context, the wall clock [s] per pipeline stage (measured in main, incl. loading) and the total."""
    device = str(config.run_configuration.device)
    report: dict[str, Any] = {
        "run_name": config.run_configuration.run_name,
        "dataset": config.run_configuration.dataset,
        "config": str(config_path),
        "host": platform.node(),
    }
    if device.startswith("cuda") and torch.cuda.is_available():
        report["device"] = physical_device or device
        report["gpu"] = torch.cuda.get_device_name(torch.device(device))
    else:
        report["device"] = device
        report["cpu"] = platform.processor() or platform.machine()
    report["velocity_source"] = config.run_configuration.velocity_source
    report["pipeline"] = [f"{k}: {v}" for action in config.run_configuration.pipeline for k, v in action.items()]
    report["stages_s"] = stages
    report["total_s"] = round(total_s, 3)
    return report


if __name__ == "__main__":
    main()
