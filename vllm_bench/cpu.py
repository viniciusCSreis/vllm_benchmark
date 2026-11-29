"""Sample Linux CPU time for a service launcher and its descendants."""

import json
import os
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread


def process_tree(root_pid, proc=Path("/proc")):
    children = defaultdict(list)
    processes = {}
    for path in proc.glob("[0-9]*/stat"):
        try:
            name, fields = path.read_text(errors="replace").rsplit(")", 1)
        except OSError:
            continue  # A short-lived process may exit during the scan.
        fields = fields.split()
        pid = int(path.parent.name)
        children[int(fields[1])].append(pid)
        # starttime distinguishes successive processes that reuse a PID.
        processes[pid] = (
            int(fields[19]),
            name.split("(", 1)[1],
            int(fields[11]) + int(fields[12]),
        )

    result = {}
    pending = [root_pid] if root_pid in processes else []
    while pending:
        pid = pending.pop()
        start, name, ticks = processes[pid]
        result[pid, start] = (name, ticks)
        pending.extend(children[pid])
    return result


@contextmanager
def cpu_monitor(path, root_pid, interval):
    if not Path("/proc/self/stat").exists():
        yield
        return

    ticks_per_second = os.sysconf("SC_CLK_TCK")
    stop = Event()
    started = time.monotonic()
    previous = process_tree(root_pid)
    with path.open("w", buffering=1) as stream:

        def monitor():
            nonlocal previous
            last = started
            while not stop.wait(interval):
                current = process_tree(root_pid)
                now = time.monotonic()
                processes = []
                for key, (name, ticks) in current.items():
                    if key in previous:
                        delta = ticks - previous[key][1]
                        cores = delta / ticks_per_second / (now - last)
                        processes.append(dict(pid=key[0], name=name, cpu_cores=cores))
                sample = {
                    "elapsed_sec": now - started,
                    "interval_sec": now - last,
                    "cpu_cores": sum(p["cpu_cores"] for p in processes)
                    if processes
                    else None,
                    "processes": processes,
                }
                stream.write(json.dumps(sample) + "\n")
                last, previous = now, current

        thread = Thread(target=monitor, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()
