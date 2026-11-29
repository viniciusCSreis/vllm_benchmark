"""Compare service resource use and vLLM demand on their saved sample clocks."""

import json
from collections import defaultdict
from statistics import mean

from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from ..metrics import GAUGES
from .data import read_samples
from .gpu_usage import device_traces

WINDOW_SEC = 5
NOTES = (
    "Lines show 5-second sample means. Gaps indicate missing samples.",
    "Sampler clocks are independent. Service traces include warm-up and shutdown.",
    "Leader CPU includes child processes. The dotted line marks one CPU core.",
    "Engine gauges count submitted requests. Tokenization time was not sampled.",
    "Repeats overlap. Dashed trials ended early.",
)


def leader_cpu(directory):
    endpoints = directory / "endpoints.json"
    services = (
        {
            endpoint["name"]
            for endpoint in json.loads(endpoints.read_text())
            if endpoint.get("role") == "leader"
        }
        if endpoints.is_file()
        else set()
    )
    for path in sorted(directory.glob("services/*/cpu_samples.jsonl")):
        name = path.parent.name
        if name in services or (
            not services and (name == "leader" or name.startswith("leader-"))
        ):
            for sample in read_samples(path):
                if sample.get("cpu_cores") is not None:
                    yield sample["elapsed_sec"], sample["cpu_cores"]


def windows(points):
    bins = defaultdict(list)
    for elapsed, value in points:
        bins[int(elapsed // WINDOW_SEC)].append(value)
    return {bucket: mean(values) for bucket, values in bins.items()}


def busiest_gpu(directory):
    readings = defaultdict(list)
    for _, _, rows in device_traces(directory).values():
        per_device = windows(
            (t, utilization) for t, utilization, _ in rows if utilization is not None
        )
        for bucket, utilization in per_device.items():
            readings[bucket].append(utilization)
    return {bucket: max(values) for bucket, values in readings.items()}


def engine_requests(directory):
    samples = read_samples(directory / "metrics_samples.jsonl")
    engines = {name for sample in samples for name in sample["engines"]}
    for sample in samples:
        counts = []
        for name in engines:
            engine = sample["engines"].get(name, {})
            values = engine.get("values", {})
            running, waiting = (
                values.get(GAUGES["running"]),
                values.get(GAUGES["waiting"]),
            )
            if not engine.get("error") and running is not None and waiting is not None:
                counts.append(running + waiting)
        if counts and len(counts) == len(engines):
            yield sample["elapsed_sec"], sum(counts)


def plot_series(axis, bins, color, partial):
    if not bins:
        return
    buckets = range(min(bins), max(bins) + 1)
    axis.plot(
        [(bucket + 0.5) * WINDOW_SEC for bucket in buckets],
        [bins.get(bucket, float("nan")) for bucket in buckets],
        color=color,
        linewidth=1.05,
        alpha=0.85,
        linestyle="--" if partial else "-",
        marker="." if len(bins) == 1 else None,
    )


def draw(figure, header_y, data, records, colors):
    axes = figure.subplots(3, 1)
    labels = {}
    for record in records:
        directory = data.directory(record)
        traces = (
            windows(leader_cpu(directory)),
            busiest_gpu(directory),
            windows(engine_requests(directory)),
        )
        if not any(traces):
            continue
        scenario = record["scenario"]
        labels[scenario] = colors[scenario]
        for axis, trace in zip(axes, traces):
            plot_series(axis, trace, colors[scenario], record["status"] != "ok")

    handles = [
        Line2D(
            [], [], color=color, linewidth=1.6, label=scenario.replace("_", " ").title()
        )
        for scenario, color in labels.items()
    ]
    if handles:
        figure.legend(
            handles=handles,
            ncol=min(len(handles), 4),
            fontsize=8,
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(0.09, header_y - 0.01),
        )
    figure.subplots_adjust(
        left=0.145,
        right=0.925,
        bottom=0.185,
        top=header_y - 0.055 - 0.018 * ((len(handles) + 3) // 4),
        hspace=0.8,
    )

    panels = [
        (
            "Leader CPU usage",
            "CPU cores",
            "Seconds since CPU sampler start",
            "Leader CPU samples unavailable",
        ),
        (
            "Busiest observed GPU",
            "Utilization (%)",
            "Seconds since GPU sampler start",
            "GPU utilization samples unavailable",
        ),
        (
            "vLLM requests running or waiting",
            "Requests",
            "Seconds since client metrics start",
            "Running and waiting request samples unavailable",
        ),
    ]
    for axis, (title, ylabel, xlabel, missing) in zip(axes, panels):
        axis.set_title(title, loc="left", fontsize=11, fontweight="bold")
        if not axis.lines:
            axis.text(
                0.5,
                0.5,
                missing,
                ha="center",
                va="center",
                transform=axis.transAxes,
                color="#526471",
                fontsize=9,
            )
            axis.set_xticks([])
            axis.set_yticks([])
            axis.spines[:].set_visible(False)
            continue
        axis.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, None), ylim=(0, None))
        axis.xaxis.set_major_locator(MaxNLocator(8, integer=True))
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(8)
        axis.yaxis.label.set_size(8)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.2)
    if axes[0].lines:
        axes[0].axhline(1, color="#75818B", linewidth=0.8, linestyle=":")
        axes[0].set_ylim(top=max(1.15, axes[0].get_ylim()[1]))
    if axes[1].lines:
        axes[1].set_ylim(0, 100)
