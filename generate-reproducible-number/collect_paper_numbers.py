#!/usr/bin/env python3
"""Collect all paper-baseline timings and stage1/stage3 measurements into one YAML.

Reads ``results/<variant>/<run>/`` produced by ``run_paper_baseline.py``:
  - ``timings.yaml``: wall clock per runner call (incl. process start-up) and untimed rendering
  - ``timing/<call>.yaml``: seconds per stage measured in ``python -m pt_lgcnn`` (``stages_s``, incl. loading)
  - ``stage1/{solver,cnn}/*measurements.yaml``, ``stage3/measurements.yaml``: final metrics

The top-level ``timing_overview`` lists the seconds per stage per variant/run: training calls
(``stage1_train_s``, ``stage2_train_s``, ``stage3_train_s``; train + val) and the test run
(``test_stage*_test_s``, ``test_total_s``). Plot-spec writing is part of each stage.

Usage (repo root):
  .venv/bin/python generate-reproducible-number/collect_paper_numbers.py
  .venv/bin/python generate-reproducible-number/collect_paper_numbers.py -o path/to/out.yaml
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = ROOT / "results"
DEFAULT_OUT = ROOT / "paper_numbers.yaml"

RUN_ORDER = (
    "full_dataset-cnn_vel",
    "steady-state-large-cnn_vel",
    "seasonal-cnn_vel",
    "steady-state-small-cnn_vel",
    "full_dataset-solver_vel",
    "steady-state-large-solver_vel",
    "seasonal-solver_vel",
    "steady-state-small-solver_vel",
    "full_dataset-true_vel",
    "steady-state-large-true_vel",
    "seasonal-true_vel",
    "steady-state-small-true_vel",
)
VARIANTS = ("rwpt-high-res", "rwpt-default", "rwpt-low-res")


def _load_yaml(path: Path) -> Any | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def _stage_timing(run_dir: Path) -> dict[str, Any]:
    """``timing/<call>.yaml`` → {call: {device, gpu, total_s, stages_s}}."""
    stages: dict[str, Any] = {}
    timing_dir = run_dir / "timing"
    if not timing_dir.is_dir():
        return stages
    for path in sorted(timing_dir.glob("*.yaml")):
        data = _load_yaml(path) or {}
        stages[path.stem] = {
            "file": str(path.relative_to(ROOT)),
            "device": data.get("device"),
            "gpu": data.get("gpu"),
            "total_s": data.get("total_s"),
            "stages_s": dict(data.get("stages_s") or {}),
        }
    return stages


def _overview(timings: dict[str, Any] | None, stages: dict[str, Any]) -> dict[str, Any]:
    """Seconds per stage (measured in ``python -m pt_lgcnn`` main, incl. loading) of the training calls and the test run."""
    out: dict[str, Any] = {}
    for call, entry in stages.items():
        for stage, seconds in entry["stages_s"].items():
            out[f"{stage}_s" if call != "test" else f"test_{stage}_s"] = seconds
        if call == "test":
            out["test_total_s"] = entry["total_s"]
    if timings is not None:
        out["wall_s"] = copy.deepcopy(timings.get("wall_s", {}))
    return out


def _stage_measurements(run_dir: Path, stage: str) -> dict[str, Any] | None:
    stage_dir = run_dir / stage
    files = {path.relative_to(stage_dir).as_posix(): _load_yaml(path) for path in sorted(stage_dir.glob("**/*measurements.yaml"))
             if "trial_" not in path.as_posix()}
    if not files:
        return None
    models = sorted(path.relative_to(stage_dir).as_posix() for path in stage_dir.glob("**/model.pt"))
    return {"measurements": files, "model_pt": models}


def collect_run(variant: str, run_name: str) -> dict[str, Any]:
    run_dir = RESULTS_ROOT / variant / run_name
    entry: dict[str, Any] = {
        "available": False,
        "path": str(run_dir.relative_to(ROOT)),
    }
    if not run_dir.is_dir():
        entry["status"] = "missing"
        return entry

    timings = _load_yaml(run_dir / "timings.yaml")
    stages = _stage_timing(run_dir)
    stage1 = _stage_measurements(run_dir, "stage1")
    stage3 = _stage_measurements(run_dir, "stage3")
    has_stage3_meas = (run_dir / "stage3" / "measurements.yaml").is_file()
    has_timings = timings is not None

    entry["status"] = "complete" if has_stage3_meas and has_timings else "incomplete"
    entry["available"] = entry["status"] == "complete"
    entry["_overview"] = _overview(timings, stages)  # collected into the top-level timing_overview
    if timings is not None:
        entry["timings"] = timings
    if stages:
        entry["stage_timing"] = stages
    if stage1 is not None:
        entry["stage1"] = stage1
    if stage3 is not None:
        entry["stage3"] = stage3
    return entry


def collect_all() -> dict[str, Any]:
    variants: dict[str, Any] = {}
    n_complete = 0
    n_total = 0
    for variant in VARIANTS:
        runs: dict[str, Any] = {}
        for run_name in RUN_ORDER:
            if not (ROOT / "config" / variant / f"{run_name}.yaml").is_file():
                continue  # high-res / low-res have only the true_vel runs
            n_total += 1
            runs[run_name] = collect_run(variant, run_name)
            if runs[run_name]["available"]:
                n_complete += 1
        variants[variant] = runs

    return {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "results_root": str(RESULTS_ROOT.relative_to(ROOT)),
        "summary": {
            "complete": n_complete,
            "total": n_total,
            "missing_or_incomplete": [
                f"{v}/{r}"
                for v, runs in variants.items()
                for r, e in runs.items()
                if not e["available"]
            ],
        },
        "timing_overview": {
            variant: {run: entry.pop("_overview") for run, entry in runs.items() if "_overview" in entry}
            for variant, runs in variants.items()
        },
        "variants": variants,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate paper-baseline numbers into one YAML")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Output path (default: {DEFAULT_OUT})",
    )
    args = parser.parse_args()

    payload = collect_all()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        yaml.safe_dump(payload, sort_keys=False, default_flow_style=False, allow_unicode=True),
        encoding="utf-8",
    )
    s = payload["summary"]
    print(
        f"Wrote {out}  ({s['complete']}/{s['total']} complete"
        + (f", incomplete: {s['missing_or_incomplete']}" if s["missing_or_incomplete"] else "")
        + ")",
        flush=True,
    )


if __name__ == "__main__":
    main()
