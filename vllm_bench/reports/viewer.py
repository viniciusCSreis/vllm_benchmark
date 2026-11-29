"""Build a local, offline index of generated benchmark reports."""

import json
import math
import os
import re
import webbrowser
from collections import Counter, defaultdict
from importlib.resources import files
from itertools import islice
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from urllib.parse import quote

import yaml


def read_metadata(path):
    try:
        text = path.read_text(encoding="utf-8")
        return yaml.safe_load(text) if path.suffix == ".yaml" else json.loads(text)
    except (OSError, ValueError, yaml.YAMLError):
        return None


def hardware(run, manifest):
    config = read_metadata(run / "config.yaml") or {}
    provider = manifest.get("provider") or config.get("provider")
    gpu = manifest.get("gpu") or config.get("modal", {}).get("gpu")
    if isinstance(gpu, str) and gpu:
        return re.sub(r":\d+$", "", gpu), gpu
    if provider == "modal" and config.get("provider") == "modal":
        return "CPU", "CPU"

    for path in run.glob("data/*/*/run_*/services/*/gpu_samples.jsonl"):
        with path.open(encoding="utf-8") as stream:
            for line in islice(stream, 12):
                try:
                    devices = json.loads(line).get("devices", [])
                except ValueError:
                    continue
                if devices:
                    models = sorted(
                        {
                            device["gpu_name"]
                            for device in devices
                            if device.get("gpu_name")
                        }
                    )
                    label = ", ".join(models) or "GPU (model unavailable)"
                    return label, label
    services = list(config.get("services", {}).values())
    if provider == "local" and services and not any(s.get("gpus") for s in services):
        return "CPU", "CPU"
    return "Unknown", "Unknown"


def report_rows(root, pdf):
    run = pdf.parent.parent
    manifest = read_metadata(run / "run.json") or {}
    source = pdf.parent / "summary.json"
    rows = read_metadata(source)
    if not rows:
        source = run / "reports/summary.json"
        rows = read_metadata(source)
    benchmarks = defaultdict(list)
    for row in rows if isinstance(rows, list) else []:
        if row.get("benchmark") and row.get("scenario"):
            benchmarks[row["benchmark"]].append(row)
    if not benchmarks:
        for trial in manifest.get("trials", []):
            benchmarks[trial.get("benchmark") or "Unknown"]
    if not benchmarks:
        benchmarks["Unknown"] = []

    relative = run.relative_to(root)
    folders = [] if not relative.parts else [relative, *relative.parents[:-1]]
    hardware_key, hardware_label = hardware(run, manifest)
    csv = source.with_name("summary.csv" if source.parent == pdf.parent else "runs.csv")
    for benchmark, trials in benchmarks.items():
        statuses = Counter(trial.get("status") for trial in trials)
        scenarios = defaultdict(list)
        for trial in trials:
            samples = scenarios[trial["scenario"]]
            latency = trial.get("query_latency_sec", trial.get("latency_sec"))
            if trial.get("status") == "ok" and type(latency) in (int, float):
                if math.isfinite(latency):
                    samples.append(latency)
        yield {
            "run": relative.as_posix() if relative.parts else root.name,
            "folders": [folder.as_posix() for folder in folders],
            "benchmark": benchmark,
            "hardware": hardware_key,
            "hardware_label": hardware_label,
            "ok": statuses["ok"],
            "failed": statuses["failed"],
            "cancelled": statuses["cancelled"],
            "total": len(trials),
            "latencies": [
                {"scenario": name, "seconds": mean(samples) if samples else None}
                for name, samples in scenarios.items()
            ],
            "pdf": quote(pdf.relative_to(root).as_posix()),
            "csv": quote(csv.relative_to(root).as_posix()) if csv.is_file() else None,
        }


def view_reports(root):
    if not root.is_dir():
        raise FileNotFoundError(f"Reports directory does not exist: {root}")

    reports = []
    for directory, folders, _ in os.walk(root):
        run = Path(directory)
        pdf = run / "reports_v2/report.pdf"
        if pdf.is_file():
            reports.extend(report_rows(root, pdf))
        folders[:] = sorted(
            name
            for name in folders
            if not name.startswith(".")
            and name not in {"data", "project", "reports_v2", "reports", "services"}
        )

    # Escape '<' to keep report metadata inside the JSON script element.
    payload = json.dumps(reports).replace("<", r"\u003c")
    template = files(__package__).joinpath("viewer.html").read_text(encoding="utf-8")
    output = root / "report-viewer.html"
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=root, prefix=".report-viewer-", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(template.replace("__REPORT_DATA__", payload))
            stream.close()
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Report viewer: {output}", flush=True)
    if not webbrowser.open(output.as_uri()):
        print("Open the HTML file in your browser.", flush=True)
