"""Compact scenario comparisons, a combined PDF, and standalone chart images."""

import csv
import json
import re
from statistics import mean
from textwrap import fill

import matplotlib as mpl
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter

from ..metrics import difference
from . import diagnostics
from .data import engine_total

INK = "#17343D"
TEAL = "#167C78"
MUTED = "#526471"
COLORS = ["#7C8795", "#4C78A8", "#24968D", "#B78037", "#8B6BA6", "#C36E64"]
ENGINE_COLORS = COLORS[1:] + COLORS[:1]
CHARTS = [
    ("query_latency_sec", "Complete-query latency", "Seconds", 1),
    ("cache_hit_pct", "Cache hit rate (weighted mean)", "Percent of queried tokens", 1),
    ("ttft_mean_sec", "Mean time to first token", "Seconds per request", 1),
    ("prompt_tokens", "Input token volume", "Tokens", 1e6),
    (
        "uncached_query_tokens",
        "Uncached prefix-query tokens",
        "Tokens",
        1e6,
    ),
    ("requests", "Completed internal LLM requests", "Requests", 1),
    ("generation_tokens", "Output (generated) token volume", "Tokens", 1e3),
    ("cache_hit_pct_by_worker", "Cache hit rate by worker", "Percent", 1),
]
STACKED = {"prompt_tokens", "requests", "generation_tokens"}
VLLM_ARGS = {
    "max_num_seqs": "Max sequences",
    "max_num_batched_tokens": "Max batched tokens",
    "max_model_len": "Max model length",
    "gpu_memory_utilization": "GPU memory utilization",
    "dtype": "Dtype",
    "tensor_parallel_size": "Tensor parallel size",
    "pipeline_parallel_size": "Pipeline parallel size",
    "quantization": "Quantization",
    "enable_prefix_caching": "Prefix caching",
    "enforce_eager": "Eager mode",
}


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else {}


def saved_count(data, *keys):
    if isinstance(data, dict):
        for key in keys:
            value = data.get(key)
            if type(value) is int and value >= 0:
                return value
    return None


def read_count(path, *keys):
    try:
        return saved_count(read_json(path), *keys)
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Interrupted trials can leave partially written metadata.
        return None


def time_to_first_token(directory, engines):
    """Pool histogram observations, rather than averaging per-engine means."""
    before = read_json(directory / "metrics_before.json")
    after = read_json(directory / "metrics_after.json")
    total = count = 0
    if not engines:
        return None
    for engine in engines:
        missing = {"values": {}, "error": "Missing engine"}
        start = before.get(engine["engine"], missing)
        end = after.get(engine["engine"], missing)
        prefix = "vllm:time_to_first_token_seconds"
        elapsed = difference(start, end, prefix + "_sum")
        observations = difference(start, end, prefix + "_count")
        if elapsed is None or observations is None:
            return None
        total += elapsed
        count += observations
    return total / count if count else None


def trial_rows(data):
    rows = []
    for record in data.records:
        hits = engine_total(record, "cache_hits")
        queries = engine_total(record, "cache_queries")
        row = {
            key: record[key]
            for key in [
                "benchmark",
                "scenario",
                "repeat",
                "status",
                "output_rows",
                "error",
            ]
        }
        row.update(
            query_latency_sec=record["latency_sec"],
            cache_hit_pct=100 * hits / queries
            if hits is not None and queries
            else None,
            ttft_mean_sec=time_to_first_token(
                data.directory(record), record["engines"]
            ),
            prompt_tokens=engine_total(record, "prompt_tokens"),
            uncached_query_tokens=queries - hits
            if queries is not None and hits is not None and queries >= hits
            else None,
            requests=engine_total(record, "requests"),
            generation_tokens=engine_total(record, "generation_tokens"),
            engines={
                engine["engine"]: {
                    key: engine.get(key)
                    for key in [
                        "prompt_tokens",
                        "requests",
                        "generation_tokens",
                        "cache_hits",
                        "cache_queries",
                    ]
                }
                for engine in record["engines"]
            },
        )
        rows.append(row)
    return rows


def label(name):
    return fill(name.replace("_", " ").capitalize(), width=9)


def format_value(value):
    return f"{value:,.3f}".rstrip("0").rstrip(".")


def format_tokens(value):
    for scale, suffix in [(1e6, "M"), (1e3, "k")]:
        if abs(value) >= scale:
            return f"{value / scale:.3g}{suffix}"
    return format_value(value)


def engine_sort_key(name):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def engine_handles(engine_colors):
    return [
        mpl.patches.Patch(color=color, label=engine)
        for engine, color in engine_colors.items()
    ]


def draw_worker_cache(axis, groups, engine_colors):
    """Show independent hit rates, which do not add up to 100 percent."""
    engines = list(engine_colors)
    if not engines:
        axis.text(0.5, 0.5, "N/A", ha="center", va="center", transform=axis.transAxes)
        axis.set_axis_off()
        return
    values = []
    for engine in engines:
        rates = []
        for rows in groups.values():
            trials = []
            for row in rows:
                metrics = row["engines"].get(engine, {})
                hits, queries = metrics.get("cache_hits"), metrics.get("cache_queries")
                if row["status"] == "ok" and hits is not None and queries:
                    trials.append(100 * hits / queries)
            rates.append(mean(trials) if trials else float("nan"))
        values.append(rates)
    palette = mpl.colormaps["YlGnBu"].with_extremes(bad="#E4E8EB")
    axis.imshow(values, cmap=palette, vmin=0, vmax=100, aspect="auto")
    axis.set_xticks(range(len(groups)), [label(name) for name in groups])
    axis.set_yticks(range(len(engines)), engines)
    axis.tick_params(axis="both", length=0, labelsize=7, pad=5)
    axis.spines[:].set_visible(False)
    for y, rates in enumerate(values):
        for x, rate in enumerate(rates):
            axis.text(
                x,
                y,
                f"{rate:.1f}%" if rate == rate else "N/A",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if rate > 50 else INK,
            )


def draw_chart(axis, chart, groups, scenario_colors, engine_colors, show_legend=True):
    key, title, unit, scale = chart
    axis.set_title(title, loc="left", color=INK, weight="bold", fontsize=10, pad=16)
    if key == "cache_hit_pct_by_worker":
        draw_worker_cache(axis, groups, engine_colors)
        return
    axis.set_ylabel(unit, fontsize=9)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#A5AFB7")
    axis.set_axisbelow(True)
    axis.grid(axis="y", color="#E4E8EB", linewidth=0.7)
    axis.tick_params(axis="both", labelsize=8, length=0, pad=5)
    axis.ticklabel_format(axis="y", style="plain", useOffset=False)
    if key.endswith("tokens"):
        axis.yaxis.set_major_formatter(
            FuncFormatter(lambda value, position: format_tokens(value * scale))
        )
    labels, annotations, maximum = [], [], 0
    for index, (scenario, rows) in enumerate(groups.items()):
        trials = [r for r in rows if r["status"] == "ok" and r[key] is not None]
        labels.append(f"{label(scenario)}\n(n={len(trials)})")
        if not trials:
            axis.text(
                index,
                0.04,
                "N/A",
                transform=axis.get_xaxis_transform(),
                ha="center",
                color=MUTED,
                fontsize=9,
            )
            continue
        values = [row[key] / scale for row in trials]
        value = mean(values)
        if key in STACKED:
            bottom = 0
            for engine, color in engine_colors.items():
                height = mean(
                    row["engines"].get(engine, {}).get(key, 0) / scale for row in trials
                )
                axis.bar(index, height, bottom=bottom, color=color, width=0.64)
                if height > 0 and value > 0:
                    red, green, blue = mpl.colors.to_rgb(color)
                    brightness = 0.299 * red + 0.587 * green + 0.114 * blue
                    axis.text(
                        index,
                        bottom + height / 2,
                        f"{100 * height / value:.1f}%",
                        ha="center",
                        va="center",
                        color=INK if brightness > 0.6 else "white",
                        fontsize=7,
                    )
                bottom += height
        else:
            axis.bar(index, value, color=scenario_colors[scenario], width=0.64)
        if len(values) > 1:
            positions = [
                index + (i / (len(values) - 1) - 0.5) * 0.22 for i in range(len(values))
            ]
            axis.scatter(
                positions,
                values,
                s=15,
                facecolor="white",
                edgecolor=INK,
                linewidth=0.7,
                zorder=3,
            )
        annotations.append((index, value))
        maximum = max(maximum, *values)
    upper = max(112 if key == "cache_hit_pct" else maximum * 1.25, 1)
    axis.set_ylim(0, upper)
    axis.set_xlim(-0.65, len(groups) - 0.35)
    axis.set_xticks(range(len(groups)), labels)
    if key == "cache_hit_pct":
        axis.set_yticks([0, 25, 50, 75, 100])
    for index, value in annotations:
        axis.text(
            index,
            value + upper * 0.025,
            format_tokens(value * scale)
            if key.endswith("tokens")
            else f"{value:.2f}%"
            if key == "cache_hit_pct"
            else f"{value:,.0f}"
            if key == "requests"
            else format_value(value),
            ha="center",
            color=INK,
            fontsize=8.5,
        )
    if key in STACKED and annotations and show_legend:
        axis.legend(
            handles=engine_handles(engine_colors),
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            ncol=1,
            frameon=False,
            fontsize=7,
            borderaxespad=0,
            handlelength=1,
        )


def benchmark_header(data, benchmark, records):
    sizes = set()
    models = set()
    settings = {key: set() for key in VLLM_ARGS}
    for record in records:
        directory = data.directory(record)
        context = read_json(directory / ".provider/client.json") or read_json(
            directory / "client.json"
        )
        global_args = record["global_args"]
        size = read_count(directory / "response.json", "dataset_size", "num_input_rows")
        if size is None:
            size = read_count(directory / "dataset.json", "selected_records")
        if size is None:
            size = saved_count(context.get("benchmark_args"), "dataset_size")
        if size is None:
            size = saved_count(global_args, "dataset_size")
        if size is not None:
            sizes.add(size)

        overrides = context.get("service_args", {})
        engine_groups = dict.fromkeys(
            service["group"]
            for service in context.get("services", [])
            if service.get("metrics_path")
        )
        engine_args = [
            {**global_args, **overrides.get(group, {})} for group in engine_groups
        ] or [global_args]
        for args in engine_args:
            if model := args.get("model"):
                models.add(model.rsplit("/", 1)[-1])
            for key in VLLM_ARGS:
                value = args.get(key)
                if isinstance(value, (str, int, float)):
                    if key == "gpu_memory_utilization" and type(value) in (int, float):
                        formatted = f"{float(value) * 100:g}%"
                    elif isinstance(value, bool):
                        formatted = "on" if value else "off"
                    elif isinstance(value, int):
                        formatted = f"{value:,}"
                    else:
                        formatted = str(value)
                    settings[key].add(formatted)

    description = f"{benchmark} | {', '.join(sorted(models)) or 'Model not recorded'}"
    if sizes:
        counts = " / ".join(f"{size:,}" for size in sorted(sizes))
        description += f" | Dataset size {counts}"
    details = [
        f"{label} {' / '.join(sorted(settings[key]))}".replace(
            " ", "\N{NO-BREAK SPACE}"
        )
        for key, label in VLLM_ARGS.items()
        if settings[key]
    ]
    return description, " | ".join(details)


def page(data, title, page_number, page_count, manifest, header, notes):
    figure = Figure(figsize=(8.5, 11), facecolor="white")
    figure.text(
        0.075,
        0.965,
        f"VLLM BENCH / {data.root.name.upper()}",
        fontsize=8.5,
        weight="bold",
        color=TEAL,
    )
    figure.text(
        0.925,
        0.965,
        f"{page_number} / {page_count}",
        fontsize=8.5,
        ha="right",
        color=INK,
    )
    figure.text(0.075, 0.925, title, fontsize=21, weight="bold", color=INK)
    description, settings = header
    provider = manifest.get("provider", "Not recorded")
    header_y = 0.89
    for text, color in (
        (description, INK),
        (f"vLLM settings  |  {settings}" if settings else "", MUTED),
        (f"Provider {provider}", MUTED),
    ):
        if text:
            wrapped = fill(text, 99, break_on_hyphens=False).replace(
                "\N{NO-BREAK SPACE}", " "
            )
            wrapped = "\n".join(line.strip(" |") for line in wrapped.splitlines())
            figure.text(0.075, header_y, wrapped, fontsize=9, color=color, va="top")
            header_y -= 0.016 * len(wrapped.splitlines()) + 0.006
    figure.add_artist(
        mpl.lines.Line2D(
            [0.075, 0.925],
            [header_y, header_y],
            transform=figure.transFigure,
            color="#DDE5E9",
            linewidth=0.8,
        )
    )
    figure.add_artist(
        mpl.lines.Line2D(
            [0.075, 0.925],
            [0.115, 0.115],
            transform=figure.transFigure,
            color="#DDE5E9",
            linewidth=0.8,
        )
    )
    for index, note in enumerate(notes):
        figure.text(0.075, 0.095 - index * 0.017, note, fontsize=7.2, color=MUTED)
    return figure, header_y


def generate(data):
    output = data.root / "reports_v2"
    output.mkdir(exist_ok=True)
    rows = trial_rows(data)
    (output / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    if rows:
        fields = [key for key in rows[0] if key != "engines"]
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    benchmarks = list(dict.fromkeys(record["benchmark"] for record in data.records))
    scenarios = list(dict.fromkeys(record["scenario"] for record in data.records))
    scenario_colors = {
        name: COLORS[i % len(COLORS)] for i, name in enumerate(scenarios)
    }
    manifest = read_json(data.root / "run.json")
    pages = output / "pages"
    pages.mkdir(exist_ok=True)
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        with PdfPages(
            output / "report.pdf",
            metadata={
                "Title": f"{data.root.name}: benchmark comparisons",
                "Author": "vllm_bench",
            },
        ) as pdf:
            for index, benchmark in enumerate(benchmarks):
                records = [r for r in data.records if r["benchmark"] == benchmark]
                header = benchmark_header(data, benchmark, records)
                selected = [row for row in rows if row["benchmark"] == benchmark]
                engines = sorted(
                    {engine for row in selected for engine in row["engines"]},
                    key=engine_sort_key,
                )
                palette = (
                    ENGINE_COLORS
                    if len(engines) <= len(ENGINE_COLORS)
                    else list(mpl.colormaps["tab20"].colors)
                )
                engine_colors = {
                    name: palette[i % len(palette)] for i, name in enumerate(engines)
                }
                groups = {
                    scenario: [r for r in selected if r["scenario"] == scenario]
                    for scenario in dict.fromkeys(r["scenario"] for r in selected)
                }
                images = output / "images" / benchmark
                images.mkdir(parents=True, exist_ok=True)
                for chart in CHARTS:
                    figure = Figure(
                        figsize=(
                            max(6, len(groups) * 1.25)
                            + (1.4 if chart[0] in STACKED else 0),
                            max(4.6, len(engines) * 0.22 + 1)
                            if chart[0] in STACKED
                            else 4.6,
                        ),
                        layout="constrained",
                    )
                    draw_chart(
                        figure.subplots(), chart, groups, scenario_colors, engine_colors
                    )
                    figure.savefig(images / f"{chart[0]}.png", dpi=200)
                    figure.clear()
                for offset, (title, charts) in enumerate(
                    [
                        ("Coordinator performance", CHARTS[:3] + CHARTS[7:]),
                        ("Execution and result validity", CHARTS[3:7]),
                        ("CPU and GPU diagnostics", None),
                    ]
                ):
                    number = index * 3 + offset + 1
                    notes = (
                        diagnostics.NOTES
                        if charts is None
                        else (
                            "Bars show means of available successful trials. "
                            "Dots show repeats when n > 1.",
                            "Cache rates use query weights. "
                            "TTFT uses observation counts across engines.",
                            "Prompts include cached tokens. "
                            "Uncached tokens = prefix queries - cache hits.",
                            "N/A indicates missing data.",
                        )
                    )
                    figure, header_y = page(
                        data,
                        title,
                        number,
                        len(benchmarks) * 3,
                        manifest,
                        header,
                        notes,
                    )
                    if charts is None:
                        diagnostics.draw(
                            figure, header_y, data, records, scenario_colors
                        )
                    else:
                        axes = figure.subplots(2, 2)
                        figure.subplots_adjust(
                            left=0.105,
                            right=0.94,
                            bottom=0.18,
                            top=header_y - 0.07,
                            wspace=0.4,
                            hspace=0.65,
                        )
                        if offset == 1 and engine_colors:
                            legend_rows = (len(engine_colors) + 3) // 4
                            figure.legend(
                                handles=engine_handles(engine_colors),
                                loc="upper left",
                                bbox_to_anchor=(0.105, header_y - 0.02),
                                ncol=4,
                                frameon=False,
                                fontsize=8,
                                borderaxespad=0,
                                handlelength=1,
                            )
                            figure.subplots_adjust(
                                top=header_y - 0.09 - legend_rows * 0.022
                            )
                        for axis, chart in zip(axes.flat, charts):
                            draw_chart(
                                axis,
                                chart,
                                groups,
                                scenario_colors,
                                engine_colors,
                                show_legend=False,
                            )
                    pdf.savefig(figure)
                    # The same page as an image, for documents that cannot
                    # embed a PDF.
                    figure.savefig(pages / f"page_{number:02d}.png", dpi=200)
                    figure.clear()
    print(f"Reports v2: {output}", flush=True)
