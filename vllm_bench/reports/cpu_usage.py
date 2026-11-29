"""CPU cores used by each service during a trial, including its engine children."""

from matplotlib.figure import Figure

from .data import read_samples


def generate(data):
    for record in data.records:
        output = (
            data.output
            / "cpu_usage"
            / record["benchmark"]
            / record["scenario"]
            / f"run_{record['repeat']}.png"
        )
        traces = {}
        for path in sorted(data.directory(record).glob("services/*/cpu_samples.jsonl")):
            samples = read_samples(path)
            if any(s.get("cpu_cores") is not None for s in samples):
                traces[path.parent.name] = samples
        if not traces:
            output.unlink(missing_ok=True)
            continue

        figure = Figure(figsize=(10, 1.5 * len(traces) + 1), layout="constrained")
        axes = figure.subplots(len(traces), 1, squeeze=False, sharex=True, sharey=True)
        figure.suptitle(
            f"{record['benchmark']} / {record['scenario']} / repeat {record['repeat']}"
            "\nCPU cores used by service and descendants"
        )
        for (axis,), (name, samples) in zip(axes, traces.items()):
            axis.plot(
                [s["elapsed_sec"] for s in samples],
                [s["cpu_cores"] for s in samples],
                color="#16737c",
                linewidth=1,
            )
            axis.axhline(1, color="gray", linewidth=0.7, linestyle="--")
            axis.set_ylabel(name)
            axis.set_ylim(bottom=0)
        axes[-1, 0].set_xlabel("Seconds since service sampler startup")
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=150)
