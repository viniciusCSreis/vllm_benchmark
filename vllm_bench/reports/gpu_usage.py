"""Plot physical GPU utilization and memory separately for each trial."""

from collections import Counter, defaultdict
from statistics import mean

from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .data import read_samples


def device_traces(directory):
    """Keep one service's clock per physical GPU, preferring the fullest trace."""
    traces = {}
    for path in sorted(directory.glob("services/*/gpu_samples.jsonl")):
        readings = defaultdict(list)
        indices = {}
        for sample in read_samples(path):
            for device in sample["devices"]:
                utilization = device.get("gpu_utilization_pct")
                memory = device.get("memory_used_mib")
                if utilization is not None or memory is not None:
                    key = device["gpu_uuid"]
                    indices[key] = device.get("gpu_index", "?")
                    readings[key].append((sample["elapsed_sec"], utilization, memory))
        for uuid, rows in readings.items():
            if uuid not in traces or len(rows) > len(traces[uuid][2]):
                # The local index can repeat across hosts, while the UUID is physical.
                traces[uuid] = (path.parent.name, f"GPU {indices[uuid]}", rows)
    return traces


def generate(data):
    for record in data.records:
        directory = data.directory(record)
        output = (
            data.output
            / "gpu_usage"
            / record["benchmark"]
            / record["scenario"]
            / f"run_{record['repeat']}.png"
        )
        traces = device_traces(directory)
        if not traces:
            output.unlink(missing_ok=True)
            continue

        figure = Figure(figsize=(11, 1.7 * len(traces) + 1.3), layout="constrained")
        axes = figure.subplots(len(traces), 2, squeeze=False, sharex=True)
        figure.suptitle(
            f"{record['benchmark']}  /  {record['scenario']}  /  "
            f"repeat {record['repeat']}",
            fontsize=16,
        )
        axes[0, 0].set_title("GPU utilization (%) · 10-second sample means")
        axes[0, 1].set_title("Framebuffer memory used (GiB)")
        max_memory = max(
            (
                mem / 1024
                for _, _, rows in traces.values()
                for _, _, mem in rows
                if mem is not None
            ),
            default=0,
        )
        labels = Counter(label for _, label, _ in traces.values())
        for (activity, memory), (service, label, rows) in zip(
            axes, sorted(traces.values(), key=lambda trace: (trace[1], trace[0]))
        ):
            bins = defaultdict(list)
            for seconds, value, _ in rows:
                if value is not None:
                    bins[int(seconds // 10)].append(value)
            activity.bar(
                [bucket * 10 for bucket in bins],
                [mean(v) for v in bins.values()],
                width=10,
                align="edge",
                color="#16737c",
            )
            activity.set_ylim(0, 105)
            activity.set_yticks([0, 50, 100])
            activity.set_ylabel(
                f"{service}\n{label}" if labels[label] > 1 else label,
                rotation=0,
                ha="right",
                va="center",
            )
            values = [value for _, value, _ in rows if value is not None]
            if values:
                activity.text(
                    0.99,
                    0.93,
                    f"Mean {mean(values):.1f}%",
                    transform=activity.transAxes,
                    ha="right",
                    va="top",
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.9},
                )
            memory.plot(
                [sec for sec, _, _ in rows],
                [mem / 1024 if mem is not None else float("nan") for _, _, mem in rows],
                color="#536784",
                linewidth=1.3,
            )
            memory.set_ylim(0, max(1, max_memory * 1.08))
            memory.yaxis.set_major_locator(MaxNLocator(3))
            for axis in (activity, memory):
                axis.grid(axis="y", alpha=0.2)
                axis.set_axisbelow(True)
                axis.spines[["top", "right"]].set_visible(False)
                axis.margins(x=0)
        figure.supxlabel(
            "Seconds since sampler startup (includes warm-up and shutdown)"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=150)

    (data.output / "gpu_usage.png").unlink(missing_ok=True)
