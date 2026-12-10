#!/usr/bin/env python3
"""Run the PT-LGCNN paper cases at three RWPT budgets (high-res, default, low-res).

Configs: ``config/<variant>/<run>.yaml``; results: ``results/<variant>/<run>/``.

Per (variant, run):
  - complete (stage3/measurements.yaml and timings.yaml): skip
  - trained models (stage3/model.pt, cnn_vel also stage1/cnn/model.pt): only the test run of these models
  - otherwise (no folder, or an interrupted training): training phase on train + val (stage1 train unless
    true_vel → stage2 train → stage3 train), then the test run (stage1 test unless true_vel → stage2 test →
    stage3 test, only the test datapoints)
``--stage1-only`` runs only stage1 (solver_vel / cnn_vel runs; continue later with ``--from-stage2``).
``--from-stage2`` re-runs stage2 → stage3 train → test on the existing stage1 output; ``--from-stage3`` re-runs
stage3 train → test on the existing stage2 output (e.g. after a stage3 crash).

After every stage and run a short notification with the estimated remaining time is printed and,
if ``<repo>/.pushover`` holds a Pushover URL, sent (``baseline_progress.py``).

Stages with ``visualize: false`` are rendered afterwards by ``python -m pt_lgcnn.plotting`` (untimed,
``render_s`` in ``timings.yaml``). Each call's ``timing.yaml`` is kept as ``timing/<stage>.yaml``;
``timings.yaml`` holds the wall clock per stage.

Usage (repo root):
  .venv/bin/python generate-reproducible-number/run_paper_baseline.py [--dry-run]
"""

from __future__ import annotations

import argparse
import copy
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from baseline_progress import Notifier, Progress

# One job per GPU at a time.
GPUS = [1, 2, 3]

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
CONFIG_ROOT = ROOT / "config"
RESULTS_ROOT = ROOT / "results"
LOG_DIR = ROOT / "logs"
PYTHON = REPO / ".venv" / "bin" / "python"
if not PYTHON.is_file():
    PYTHON = Path(sys.executable)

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

# tqdm bars in the ``python -m pt_lgcnn`` calls (``--progress-bars``).
PROGRESS_BARS = False
TIMINGS_FILE = "timings.yaml"
# ``--stage1-epochs`` / ``--stage3-epochs``: override ``training.epochs`` of every config (None = the YAML value).
EPOCHS: dict[str, int | None] = {"stage1": None, "stage3": None}

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def git_state() -> dict[str, Any]:
    """Commit of the code that produced the numbers; ``dirty`` = uncommitted changes to tracked files."""

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}


def _load_template(variant: str, run_name: str) -> dict:
    """Load ``config/<variant>/<run>.yaml`` with includes resolved."""
    from pt_lgcnn.config.yaml_includes import load_yaml_with_includes

    path = CONFIG_ROOT / variant / f"{run_name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(path)
    return copy.deepcopy(load_yaml_with_includes(path))


def _write_working_cfg(run_dir: Path, cfg: dict) -> Path:
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "working_config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path


def _renders_images(cfg: dict, stage: str) -> bool:
    """``visualize`` of ``stage``: images are rendered during the run."""
    return bool(cfg.get("general_configuration", {}).get(stage, {}).get("general", {}).get("visualize", False))


def _prepare_test_metrics(cfg: dict) -> None:
    """Evaluate the U-Nets on full fields with batch size 1."""
    for stage in ("stage1", "stage3"):
        mp = cfg["general_configuration"][stage].get("model_parameters")
        if mp is not None:
            mp["batchsize"] = 1
            mp["bool_cutouts"] = False


def render_specs(stage_dir: Path) -> None:
    """Render all plot specs (npy + yaml) below ``stage_dir`` to images."""
    subprocess.run([str(PYTHON), "-m", "pt_lgcnn.plotting", str(stage_dir)], cwd=str(REPO), check=True)


def run_code(cfg_path: Path) -> None:
    env = os.environ.copy()
    if not PROGRESS_BARS:
        env.setdefault("TQDM_DISABLE", "1")  # tqdm treats any non-empty value as "disable"
    subprocess.run([str(PYTHON), "-m", "pt_lgcnn", str(cfg_path)], cwd=str(REPO), check=True, env=env)


class JobRunner:
    def __init__(
        self,
        variant: str,
        run_name: str,
        gpu: int,
        dry_run: bool = False,
        *,
        from_stage2: bool = False,
        from_stage3: bool = False,
        stage1_only: bool = False,
        progress: Progress | None = None,
    ):
        self.variant = variant
        self.run_name = run_name
        self.gpu = gpu
        self.device = f"cuda:{gpu}"
        self.dry_run = dry_run
        self.from_stage2 = from_stage2
        self.from_stage3 = from_stage3
        self.stage1_only = stage1_only
        self.run_dir = RESULTS_ROOT / variant / run_name
        self.timings: dict[str, int] = {}
        self.render_timings: dict[str, int] = {}
        self.unrendered_stages: set[str] = set()  # stages that ran with visualize: false
        self.mode = "unknown"
        self.progress = progress

    def planned_stages(self) -> list[str]:
        """Timed stages ``run`` will execute (same decision as ``run``)."""
        stage1 = ["stage1"] if self.needs_stage1() else []
        if self.stage1_only:
            return stage1
        if self.from_stage3:
            return ["stage3_train", "test"]
        if self.from_stage2:
            return ["stage2", "stage3_train", "test"]
        if self.is_complete():
            return []
        if self.has_models():
            return ["test"]
        return stage1 + ["stage2", "stage3_train", "test"]

    def _invoke(self, cfg: dict, stage: str) -> None:
        cfg = copy.deepcopy(cfg)
        cfg["run_configuration"]["device"] = self.device
        if self.dry_run:
            print(
                f"[dry-run] {self.variant}/{self.run_name} {stage} "
                f"pipeline={cfg['run_configuration']['pipeline']} device={self.device}",
                flush=True,
            )
            return
        path = _write_working_cfg(self.run_dir, cfg)
        run_code(path)
        self._keep_timing(stage)

    def _keep_timing(self, stage: str) -> None:
        """Move this call's ``timing.yaml`` to ``timing/<stage>.yaml``."""
        src = self.run_dir / "timing.yaml"
        if not src.is_file():
            print(f"WARN  no timing.yaml after {self.variant}/{self.run_name} {stage}", flush=True)
            return
        dst_dir = self.run_dir / "timing"
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), dst_dir / f"{stage}.yaml")

    def _timed(self, stage: str, cfg: dict) -> None:
        t0 = time.time()
        if self.progress is not None and not self.dry_run:
            self.progress.stage_started(self.variant, self.run_name, stage)
        self._invoke(cfg, stage)
        self.timings[stage] = int(round(time.time() - t0))
        if self.progress is not None and not self.dry_run:
            self.progress.stage_done(self.variant, self.run_name, stage, self.timings[stage])

    def render_stage(self, stage: str) -> None:
        """Render ``<run>/<stage>`` (untimed) if that stage ran with ``visualize: false``; failures only warn."""
        if stage not in self.unrendered_stages:
            return
        self.unrendered_stages.discard(stage)
        stage_dir = self.run_dir / stage
        if self.dry_run:
            print(f"[dry-run] {self.variant}/{self.run_name} render {stage_dir}", flush=True)
            return
        t0 = time.time()
        try:
            render_specs(stage_dir)
        except subprocess.CalledProcessError as exc:
            print(f"WARN  rendering {stage_dir} failed: {exc}", flush=True)
        self.render_timings[stage] = self.render_timings.get(stage, 0) + int(round(time.time() - t0))  # train + test

    def _cfg_with_pipeline(self, pipeline: list[dict]) -> dict:
        cfg = _load_template(self.variant, self.run_name)
        cfg["run_configuration"]["pipeline"] = pipeline
        cfg["run_configuration"]["device"] = self.device
        for stage, epochs in EPOCHS.items():
            training = cfg["general_configuration"][stage].get("training")
            if epochs is not None and training is not None:
                training["epochs"] = epochs
        for action in pipeline:
            for stage in action:
                if stage in ("stage1", "stage2", "stage3") and not _renders_images(cfg, stage):
                    self.unrendered_stages.add(stage)
        return cfg

    def velocity_source(self) -> str:
        return _load_template(self.variant, self.run_name)["run_configuration"]["velocity_source"]

    def needs_stage1(self) -> bool:
        """``velocity_source: solver | cnn``: stage2 reads the stage1 velocities (solver_vel, cnn_vel)."""
        return self.velocity_source() != "truth"

    def is_complete(self) -> bool:
        return (self.run_dir / "stage3" / "measurements.yaml").is_file() and (self.run_dir / TIMINGS_FILE).is_file()

    def models(self) -> list[Path]:
        """The trained U-Nets the test run loads."""
        models = [self.run_dir / "stage3" / "model.pt"]
        if self.velocity_source() == "cnn":
            models.append(self.run_dir / "stage1" / "cnn" / "model.pt")
        return models

    def has_models(self) -> bool:
        return all(model.is_file() for model in self.models())

    def write_timings(self) -> None:
        if self.dry_run:
            return
        timing_dir = self.run_dir / "timing"
        timings_path = self.run_dir / TIMINGS_FILE
        previous = (yaml.safe_load(timings_path.read_text()) or {}) if timings_path.is_file() else {}
        payload = {
            "run": self.run_name,
            "variant": self.variant,
            "device": self.device,
            "mode": self.mode,
            "finished_at": now(),
            "git": git_state(),
            # stages of earlier calls (e.g. stage1 before --from-stage2) are kept; "total" is this call's
            "wall_s": {**previous.get("wall_s", {}), **self.timings},
            "render_s": {**previous.get("render_s", {}), **self.render_timings},  # untimed image rendering
            "timing_files": sorted(p.name for p in timing_dir.glob("*.yaml")) if timing_dir.is_dir() else [],
        }
        self.run_dir.mkdir(parents=True, exist_ok=True)
        timings_path.write_text(yaml.safe_dump(payload, sort_keys=False))

    def _test_run(self) -> None:
        """One call: every stage in mode test (only the test datapoints, recomputed; the models are loaded)."""
        pipeline = ([{"stage1": "test"}] if self.needs_stage1() else []) + [{"stage2": "test"}, {"stage3": "test"}]
        cfg = self._cfg_with_pipeline(pipeline)
        _prepare_test_metrics(cfg)
        self._timed("test", cfg)

    def _run_stage2(self) -> None:
        self._timed("stage2", self._cfg_with_pipeline([{"clean": "results-stage2"}, {"stage2": "train"}]))

    def _run_stage1(self) -> None:
        self._timed("stage1", self._cfg_with_pipeline([{"clean": "results-stage1"}, {"stage1": "train"}]))
        self.render_stage("stage1")

    def _run_stage3_train(self) -> None:
        self._timed(
            "stage3_train",
            self._cfg_with_pipeline([{"clean": "results-stage3"}, {"stage3": "train"}]),
        )
        self.render_stage("stage3")

    def _require_stage1(self) -> None:
        velocities = self.run_dir / "stage1" / self.velocity_source() / "velocity"
        if self.needs_stage1() and not self.dry_run and not (velocities.is_dir() and any(velocities.iterdir())):
            raise FileNotFoundError(f"Missing {velocities} (solver_vel / cnn_vel need stage1; run with --stage1-only first)")

    def run_full(self) -> None:
        if not self.dry_run:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        if self.needs_stage1():
            self._run_stage1()
        self._run_stage2()
        self.render_stage("stage2")
        self._run_stage3_train()
        self._test_and_render()

    def run_stage1_only(self) -> None:
        if not self.dry_run:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self._run_stage1()

    def run_test_only(self) -> None:
        self._test_and_render()

    def _test_and_render(self) -> None:
        self._test_run()
        for stage in ("stage1", "stage2", "stage3"):
            self.render_stage(stage)

    def run_from_stage2(self) -> None:
        """Reuse the existing stage1 output; re-run stage2 → stage3 train → test."""
        if not self.dry_run:
            self.run_dir.mkdir(parents=True, exist_ok=True)
        self._require_stage1()
        self._run_stage2()
        self.render_stage("stage2")
        self._run_stage3_train()
        self._test_and_render()

    def run_from_stage3(self) -> None:
        """Reuse the existing stage1 / stage2 output; re-run stage3 train → test."""
        stage2_timing = self.run_dir / "timing" / "stage2.yaml"  # written only after stage2 succeeded
        if not stage2_timing.is_file():
            raise FileNotFoundError(f"Missing {stage2_timing} for --from-stage3 (stage2 did not finish)")
        self._run_stage3_train()
        self._test_and_render()

    def run(self) -> str:
        label = f"{self.variant}/{self.run_name}"
        if self.stage1_only and not self.needs_stage1():
            print(f"SKIP  {label} (no stage1 for velocity_source: truth)", flush=True)
            return f"skip:{label}"
        if self.stage1_only:
            self.mode, action = "stage1_only", self.run_stage1_only
        elif self.from_stage3:
            self.mode, action = "from_stage3", self.run_from_stage3
        elif self.from_stage2:
            self.mode, action = "from_stage2", self.run_from_stage2
        elif self.is_complete():
            print(f"SKIP  {label}", flush=True)
            return f"skip:{label}"
        elif self.has_models():
            self.mode, action = "test_only", self.run_test_only
        else:  # no folder or an interrupted training: the cleans of each call start the stages from scratch
            self.mode, action = "full", self.run_full
        print(f"{self.mode.upper()}  {label} on {self.device}", flush=True)
        t0 = time.time()
        action()
        self.timings["total"] = int(round(time.time() - t0))
        self.write_timings()
        return f"{self.mode}:{label}"


def _worker(
    gpu: int,
    jobs: queue.Queue,
    dry_run: bool,
    results: list,
    lock: threading.Lock,
    *,
    from_stage2: bool = False,
    from_stage3: bool = False,
    stage1_only: bool = False,
    progress: Progress | None = None,
) -> None:
    while True:
        try:
            variant, run_name = jobs.get_nowait()
        except queue.Empty:
            return
        t0 = time.time()
        try:
            status = JobRunner(
                variant,
                run_name,
                gpu,
                dry_run=dry_run,
                from_stage2=from_stage2,
                from_stage3=from_stage3,
                stage1_only=stage1_only,
                progress=progress,
            ).run()
            with lock:
                results.append({"status": status, "gpu": gpu, "ok": True})
            if progress is not None and not dry_run:
                progress.job_done(variant, run_name, status, time.time() - t0)
        except Exception as exc:  # noqa: BLE001 — record and continue other jobs
            with lock:
                results.append(
                    {
                        "status": f"fail:{variant}/{run_name}",
                        "gpu": gpu,
                        "ok": False,
                        "error": str(exc),
                    }
                )
            print(f"FAIL  {variant}/{run_name} on cuda:{gpu}: {exc}", flush=True)
            if progress is not None and not dry_run:
                progress.job_done(variant, run_name, "fail", time.time() - t0, error=str(exc))
        finally:
            jobs.task_done()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the paper baseline")
    parser.add_argument("--dry-run", action="store_true", help="Print planned actions only")
    parser.add_argument(
        "--stage1-only",
        action="store_true",
        help="Run only stage1 (Darcy solve / U-Net) of the solver_vel and cnn_vel runs; continue with --from-stage2",
    )
    parser.add_argument(
        "--from-stage2",
        action="store_true",
        help="Skip stage1; re-run stage2 → stage3 train → test (reuse the existing stage1 output)",
    )
    parser.add_argument(
        "--from-stage3",
        action="store_true",
        help="Skip stage1 and stage2; re-run stage3 train → test (reuse the existing stage2 output)",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="",
        help="Comma-separated run names, run in this order (default: all, RUN_ORDER)",
    )
    parser.add_argument(
        "--progress-bars",
        action="store_true",
        help="Show tqdm progress bars (default: off, per-epoch log lines only)",
    )
    parser.add_argument(
        "--no-notify",
        action="store_true",
        help="Do not send Pushover notifications (they are still printed)",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default="",
        help=f"Comma-separated GPU indices, one job per GPU at a time (default: {GPUS})",
    )
    parser.add_argument(
        "--variants",
        type=str,
        default="",
        help="Comma-separated variants, run in this order (default: all VARIANTS)",
    )
    parser.add_argument(
        "--stage1-epochs",
        type=int,
        default=None,
        help="Override stage1 training.epochs (U-Net of cnn_vel) of every config (default: the YAML value)",
    )
    parser.add_argument(
        "--stage3-epochs",
        type=int,
        default=None,
        help="Override stage3 training.epochs of every config (default: the YAML value)",
    )
    args = parser.parse_args()
    global PROGRESS_BARS
    PROGRESS_BARS = args.progress_bars
    EPOCHS.update(stage1=args.stage1_epochs, stage3=args.stage3_epochs)

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    # Jobs run in the given order (variants outer, runs inner); defaults: VARIANTS, RUN_ORDER.
    runs = [s.strip() for s in args.only.split(",") if s.strip()] or list(RUN_ORDER)
    variants = [s.strip() for s in args.variants.split(",") if s.strip()] or list(VARIANTS)
    for name, given, known in (("--only", runs, RUN_ORDER), ("--variants", variants, VARIANTS)):
        unknown = [x for x in given if x not in known]
        if unknown:
            parser.error(f"{name}: unknown {unknown}")
    if sum((args.stage1_only, args.from_stage2, args.from_stage3)) > 1:
        parser.error("--stage1-only, --from-stage2 and --from-stage3 are mutually exclusive")
    gpus = [int(s) for s in args.gpus.split(",") if s.strip()] or list(GPUS)

    job_q: queue.Queue = queue.Queue()
    plans: dict[tuple[str, str], list[str]] = {}
    for variant in variants:
        for run_name in runs:
            if not (CONFIG_ROOT / variant / f"{run_name}.yaml").is_file():
                continue  # e.g. high-res / low-res have only the true_vel runs
            job_q.put((variant, run_name))
            plans[(variant, run_name)] = JobRunner(
                variant,
                run_name,
                gpus[0],
                from_stage2=args.from_stage2,
                from_stage3=args.from_stage3,
                stage1_only=args.stage1_only,
            ).planned_stages()
    notifier = Notifier(REPO / ".pushover", enabled=not (args.dry_run or args.no_notify))
    progress = Progress(plans, len(gpus), notifier)

    git = git_state()
    print(
        f"paper baseline  commit={git['commit'][:10]}{' (DIRTY)' if git['dirty'] else ''}  "
        f"GPUS={gpus}  jobs={job_q.qsize()}  stage1_only={args.stage1_only}  from_stage2={args.from_stage2}  "
        f"from_stage3={args.from_stage3}  "
        f"results={RESULTS_ROOT}  notify={'on' if notifier.url else 'off'}",
        flush=True,
    )
    if not args.dry_run:
        progress.started()

    results: list[dict[str, Any]] = []
    lock = threading.Lock()
    t0 = time.time()
    threads = [
        threading.Thread(
            target=_worker,
            args=(gpu, job_q, args.dry_run, results, lock),
            kwargs={
                "from_stage2": args.from_stage2,
                "from_stage3": args.from_stage3,
                "stage1_only": args.stage1_only,
                "progress": progress,
            },
            daemon=True,
        )
        for gpu in gpus
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    total = int(round(time.time() - t0))
    summary = {
        "finished_at": now(),
        "git": git_state(),
        "gpus": gpus,
        "total_wall_s": total,
        "jobs": results,
    }
    n_fail = sum(1 for r in results if not r.get("ok", True))
    if args.dry_run:
        print(f"Done (dry-run). failures={n_fail}", flush=True)
    else:
        summary_path = RESULTS_ROOT / "pipeline_timings.yaml"
        summary_path.write_text(yaml.safe_dump(summary, sort_keys=False))
        print(f"Done ({total}s). summary={summary_path} failures={n_fail}", flush=True)
        progress.all_done(total, n_fail)
    if n_fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
