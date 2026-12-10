"""Render the annual load profile (injection temperature and rate) from a yaml spec.

    python -m pt_lgcnn.plotting.load_profile images/simulation_config_plot.yaml

The yaml points to the injection settings (``source``, a ``hps_settings.json`` relative to the yaml,
with ``injection_temp`` [°C] and ``injection_rate`` [m³/s] over the year fraction) and holds the
ambient temperature, labels and output settings; the figure is written next to it as ``<stem>.<format>``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.fonttype"] = 42

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

DAYS_PER_YEAR = 365.0  # year fractions are mapped onto a non-leap calendar year
MONTH_STARTS = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan"]


def load_series(settings: dict, key: str) -> tuple[np.ndarray, np.ndarray]:
    """``(time [d], value)`` of one injection series, sorted by time."""
    values = settings[key]["values"]
    times = sorted(values, key=float)
    return np.array([float(x) for x in times]) * DAYS_PER_YEAR, np.array([float(values[x]) for x in times])


def render(yaml_path: str | Path) -> Path:
    yaml_path = Path(yaml_path)
    spec = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    labels, out = spec["labels"], spec["output"]
    settings = json.loads((yaml_path.parent / spec["source"]).read_text(encoding="utf-8"))
    t, temp_C = load_series(settings, "injection_temp")
    t_rate, rate_m3_s = load_series(settings, "injection_rate")
    rc = {"font.size": out["fontsize"]}
    if out.get("usetex"):
        rc.update({"text.usetex": True, "text.latex.preamble": out.get("latex_preamble", ""), "font.family": "serif"})
    with matplotlib.rc_context(rc):
        fig = Figure(figsize=tuple(out["figsize"]), layout="constrained")
        ax_t = fig.add_subplot(1, 1, 1)
        ax_q = ax_t.twinx()
        ax_t.set_zorder(ax_q.get_zorder() + 1)  # temperature line above the rate area
        ax_t.patch.set_visible(False)

        q = ax_q.fill_between(t_rate, rate_m3_s * 1000.0,  # m³/s -> L/s
                              color="0.82", linewidth=0, label=labels["Q_legend"])
        (amb,) = ax_t.plot(t[[0, -1]], [spec["T_amb_C"]] * 2, ":", color="k", linewidth=0.8, label=labels["T_amb_legend"])
        (temp,) = ax_t.plot(t, temp_C, color="tab:blue", linewidth=1.3, label=labels["T_legend"])

        ax_t.set_xlim(t[0], t[-1])
        ax_t.set_xticks(MONTH_STARTS, MONTHS)
        ax_t.set_xlabel(labels["x"])
        ax_t.set_ylabel(labels["T_axis"])
        ax_t.yaxis.set_major_locator(MultipleLocator(2))
        ax_q.set_ylabel(labels["Q_axis"])
        ax_q.set_ylim(0, None)
        ax_t.grid(axis="y", color="0.9", linewidth=0.5)
        ax_t.legend(handles=[temp, amb, q], loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=3, frameon=False)

        out_path = yaml_path.parent / f"{yaml_path.name.removesuffix('.yaml')}.{out['format']}"
        fig.savefig(out_path, format=out["format"], dpi=out.get("dpi", 300))
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=Path)
    for path in parser.parse_args(argv).paths:
        print(f"wrote: {render(path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
