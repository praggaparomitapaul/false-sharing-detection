"""Shared helpers: run a command under `perf stat` and parse the CSV output."""
import os
import re
import subprocess
import tempfile


def norm_event(name):
    """'cpu_core/instructions/u' -> 'instructions', 'cycles:u' -> 'cycles'."""
    name = name.strip()
    m = re.match(r"^[\w\-]+/([^/]+)/\w*$", name)
    if m:
        name = m.group(1)
    name = re.sub(r":[ukhGHp]+$", "", name)
    return name


def parse_perf_csv(text):
    """Return {event: (count or None, pct_running or None)} from `perf stat -x,` output."""
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        f = line.split(",")
        if len(f) < 3:
            continue
        raw, ev = f[0], norm_event(f[2])
        if not ev:
            continue
        try:
            val = float(raw)
        except ValueError:
            val = None  # <not counted> / <not supported>
        pct = None
        if len(f) > 4:
            try:
                pct = float(f[4])
            except ValueError:
                pct = None
        if ev in out and out[ev][0] is not None and val is not None:
            val += out[ev][0]  # hybrid CPUs report one line per PMU -> sum them
        out[ev] = (val, pct)
    return out


def perf_stat(cmd, events, env=None, timeout=600, cwd=None):
    """Run cmd (list) under perf stat. Returns (counts_dict, stdout, stderr, returncode)."""
    fd, path = tempfile.mkstemp(prefix="perf_", suffix=".csv")
    os.close(fd)
    full = ["perf", "stat", "-x,", "-o", path, "-e", ",".join(events), "--"] + list(cmd)
    try:
        p = subprocess.run(full, env=env, cwd=cwd, timeout=timeout,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True)
        rc, so, se = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        rc, so, se = -999, "", "TIMEOUT"
    try:
        with open(path) as f:
            counts = parse_perf_csv(f.read())
    except OSError:
        counts = {}
    os.unlink(path)
    return counts, so, se, rc


def parse_result_line(stdout):
    """Parse the 'RESULT k=v k=v ...' line printed by the kernels."""
    for line in stdout.splitlines():
        if line.startswith("RESULT "):
            d = {}
            for tok in line.split()[1:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    d[k] = v
            return d
    return {}


def read_events(path):
    evs = []
    with open(path) as f:
        for line in f:
            line = line.split("#")[0].strip()
            if line:
                evs.append(line)
    return evs
