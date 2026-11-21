"""
What is running, how far along it is, and what has finished but not been read.

    ./status.sh                     # everything in flight + results not yet read
    ./status.sh --all               # include runs whose read-out is current
    ./status.sh --days 14           # widen the finished-results window
    watch -c -n 60 './status.sh --color always'

Login-node safe: it reads `squeue`, `sacct`, the tail of each job's log and the
small result JSONs. It never loads a token cache and never walks a shared mount.

`squeue` is the truth about a live job. This cluster's accounting has been seen
to return a RECYCLED id -- `sacct -j 2010628` named a finished job of someone
else's while `squeue` had that id pending as ours -- and to lag minutes behind a
job that has already written its results. So sacct is used only for history,
any id still in `squeue` is dropped from it, and the filesystem (a result JSON,
a log's own last line) outranks both.

Four grids:

  IN FLIGHT     one row per SLURM job of this user, with the fold and epoch its
                log has reached, the validation AUC so far, and an ETA
                extrapolated from the folds that have finished
  NOT YET READ  runs that wrote a result JSON whose experiment notebook is
                OLDER than the JSON, i.e. a number that exists and has not been
                pulled into a read-out
  READ-OUTS     one row per experiment folder: how many result files it holds,
                when its notebook last ran, and how many files postdate it
  PROBLEMS      jobs that failed, timed out or were cancelled, and logs holding
                a traceback, a FAILED line or an OOM

Progress comes from the log lines every runner prints -- `fold K ep N ... val_auc A`,
`<TAG> fold K: val AUC A`, `<TAG> CV macro AUC A | TEST macro AUC B`, `wrote <path>`
-- so LocusFusion, GenomeFusion, DrugFusion and the abstract runners all parse
with the same patterns. A job whose log has not appeared yet shows as queued
with no progress, which is what PENDING means.

The ETA column extrapolates from COMPLETED folds only (elapsed / folds done x
folds left). Before the first fold lands it is blank rather than guessed, and it
assumes the remaining folds cost what the finished ones did -- early stopping
makes that an estimate, not a promise.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "outputs" / "logs"
#: This account also runs LLM-eval jobs. `squeue -o %o` gives a job's batch
#: SCRIPT but not its arguments -- SLURM does not keep them -- so "ours" is
#: "submitted from this repo", and a PENDING job's experiment and run stay
#: unknown until its log appears. That is why a pending row shows its job name.
NOT_OURS = ("sys/dashboard", "bc_jupyter")

C = {"reset": "\033[0m", "bold": "\033[1m", "dim": "\033[2m", "red": "\033[31m",
     "green": "\033[32m", "yellow": "\033[33m", "blue": "\033[34m", "cyan": "\033[36m"}
STATE_COLOR = {"RUNNING": "green", "PENDING": "yellow", "COMPLETED": "cyan",
               "FAILED": "red", "TIMEOUT": "red", "CANCELLED": "red",
               "OUT_OF_MEMORY": "red", "NODE_FAIL": "red"}


def paint(s, name, on):
    return f"{C[name]}{s}{C['reset']}" if on and name in C else s


# ---- SLURM ---------------------------------------------------------------------
def _run(cmd):
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return out.stdout if out.returncode == 0 else ""


def _secs(v):
    """SLURM elapsed / limit ('1-02:03:04', '12:34', 'UNLIMITED') -> seconds."""
    v = (v or "").strip()
    if not v or v in ("UNLIMITED", "INVALID", "Unknown", "N/A"):
        return None
    days, _, rest = v.rpartition("-") if "-" in v else ("0", "", v)
    parts = [float(p) for p in rest.split(":")] if rest else [0]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return int(float(days or 0) * 86400 + parts[0] * 3600 + parts[1] * 60 + parts[2])


def hms(sec):
    if sec is None:
        return ""
    sec = int(sec)
    d, sec = divmod(sec, 86400)
    h, sec = divmod(sec, 3600)
    m = sec // 60
    return f"{d}d{h:02d}h" if d else (f"{h}:{m:02d}" if h else f"{m}m")


def queue(user, only_ours=True):
    fmt = "%i|%j|%T|%M|%l|%R|%P|%N|%o"
    rows = []
    for line in _run(["squeue", "-h", "-u", user, "-o", fmt]).splitlines():
        f = line.split("|")
        if len(f) < 9 or any(k in f[1] for k in NOT_OURS):
            continue
        cmd = f[8].strip()
        if only_ours and not cmd.startswith(str(ROOT)):
            continue
        rows.append({"jobid": f[0].strip(), "name": f[1].strip(), "state": f[2].strip(),
                     "elapsed": _secs(f[3]), "limit": _secs(f[4]),
                     "reason": f[5].strip(), "part": f[6].strip(), "node": f[7].strip(),
                     "cmd": cmd})
    return rows


def recent(user, hours):
    since = time.strftime("%Y-%m-%dT%H:%M", time.localtime(time.time() - hours * 3600))
    fmt = "JobID,JobName%60,State,Elapsed,ExitCode,End"
    rows = []
    for line in _run(["sacct", "-u", user, "-S", since, "-X", "-n", "-P",
                      "-o", fmt]).splitlines():
        f = line.split("|")
        if len(f) < 6 or any(k in f[1] for k in NOT_OURS):
            continue
        rows.append({"jobid": f[0].strip(), "name": f[1].strip(),
                     "state": f[2].strip().split()[0], "elapsed": _secs(f[3]),
                     "exit": f[4].strip(), "end": f[5].strip()})
    return rows


# ---- logs ----------------------------------------------------------------------
CMD_RE = re.compile(r"^\+ (?:python|.*?/python) -m (\S+)(.*)$")
EP_RE = re.compile(r"^\s+fold (\d+) ep\s+(\d+) loss ([\d.naN]+) val_auc ([\d.naN]+)")
FOLD_RE = re.compile(r"^\[\w+\] (\S+) fold (\d+): val (?:macro )?AUC ([\d.naN]+)")
SPLIT_RE = re.compile(r"folds=\[([\d, ]+)\]")
CV_RE = re.compile(r"CV macro AUC ([\d.naN]+) \| TEST macro AUC ([\d.naN]+)")
WROTE_RE = re.compile(r"wrote (\S+\.json)")
BAD_RE = re.compile(r"Traceback|\[FAILED\]|CUDA out of memory|srun: error|"
                    r"OutOfMemoryError|RuntimeError|slurmstepd: error")
#: `arch/render` prints "0 step(s) FAILED" when everything worked
OK_RE = re.compile(r"\b0 step\(s\) FAILED|0 failed")
ARG_RE = re.compile(r"--(\S+)\s+((?:(?!--)\S+\s*)*)")


def tail(path, n_bytes=200_000):
    try:
        with open(path, "rb") as f:
            size = f.seek(0, os.SEEK_END)
            f.seek(max(0, size - n_bytes))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def head(path, n_bytes=8_000):
    try:
        with open(path, "rb") as f:
            return f.read(n_bytes).decode("utf-8", "replace")
    except OSError:
        return ""


def log_path(name, jobid):
    p = LOGS / f"{name}-{jobid}.out"
    if p.exists():
        return p
    hits = sorted(LOGS.glob(f"*-{jobid}.out"))
    return hits[0] if hits else None


def parse_args_line(rest):
    out = {}
    for m in ARG_RE.finditer(rest):
        out[m.group(1)] = m.group(2).strip()
    return out


def from_command(cmd):
    """module / --out / --run / --drugs from `squeue -o %o`, for a job with no
    log yet. The wrapper is `job.sbatch python -m <module> ...`."""
    g = {}
    m = re.search(r"-m\s+(\S+)(.*)$", cmd or "")
    if not m:
        return g
    a = parse_args_line(m.group(2))
    g["module"] = m.group(1)
    g["out"] = a.get("out", "")
    g["run"] = a.get("run", "")
    if a.get("drugs"):
        g["tag"] = a["drugs"].split()[0]
    if "folds" in a:
        g["folds_total"] = len(a["folds"].split())
    return g


def parse_log(path, cmd=None):
    """What the log says about one job's progress, over what the command says."""
    g = {"module": "", "out": "", "run": "", "tag": "", "folds_total": None,
         "folds_done": [], "fold": None, "epoch": None, "last_auc": None,
         "best_auc": None, "cv": None, "test": None, "wrote": [], "bad": []}
    g.update({k: v for k, v in from_command(cmd).items() if v})
    if path is None:
        return g
    txt = head(path) + "\n" + tail(path)
    for line in txt.splitlines():
        m = CMD_RE.match(line)
        if m:
            g["module"] = m.group(1)
            a = parse_args_line(m.group(2))
            g["out"] = a.get("out", g["out"])
            g["run"] = a.get("run", g["run"])
            g["tag"] = (a.get("drugs", "") or "").split()[0] if a.get("drugs") else ""
            if "folds" in a:
                g["folds_total"] = len(a["folds"].split())
            continue
        m = SPLIT_RE.search(line)
        if m and g["folds_total"] is None:
            g["folds_total"] = len(m.group(1).split(","))
        m = EP_RE.match(line)
        if m:
            g["fold"], g["epoch"] = int(m.group(1)), int(m.group(2))
            try:
                g["last_auc"] = float(m.group(4))
                g["best_auc"] = max(g["best_auc"] or 0.0, g["last_auc"])
            except ValueError:
                pass
            continue
        m = FOLD_RE.match(line)
        if m:
            g["tag"] = g["tag"] or m.group(1)
            if int(m.group(2)) not in g["folds_done"]:
                g["folds_done"].append(int(m.group(2)))
            continue
        m = CV_RE.search(line)
        if m:
            g["cv"], g["test"] = m.group(1), m.group(2)
        m = WROTE_RE.search(line)
        if m:
            g["wrote"].append(m.group(1))
        if BAD_RE.search(line) and not OK_RE.search(line):
            g["bad"].append(line.strip()[:120])
    return g


# ---- experiments and read-outs -------------------------------------------------
def experiment_of(out_path, run, module):
    """(folder, run) a job's results belong to, as a label."""
    p = (out_path or "").rstrip("/")
    if p.startswith("experiments/"):
        bits = p.split("/")
        return bits[1], bits[-1]
    if p:
        bits = p.split("/")
        if "results" in bits:
            i = bits.index("results")
            return "/".join(bits[i + 1:i + 2]) or "outputs", bits[-1]
        return bits[-2] if len(bits) > 1 else "outputs", bits[-1]
    model = (module or "").split(".")[1] if "." in (module or "") else "?"
    return model, run or "?"


def notebook_time(folder):
    """When this experiment's read-out last executed, by newest notebook mtime."""
    for d in (ROOT / "experiments" / folder, ROOT / "models" / folder):
        if d.is_dir():
            nbs = [p for p in d.glob("*.ipynb") if "checkpoint" not in p.name]
            if nbs:
                return max(p.stat().st_mtime for p in nbs), d
    return None, None


def result_files(days):
    """Every result JSON written in the window, with its folder and run."""
    cutoff = time.time() - days * 86400
    out = []
    for pat in ("experiments/*/results/*/*.json", "outputs/results/*/*/*.json"):
        for p in ROOT.glob(pat):
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_mtime < cutoff:
                continue
            rel = p.relative_to(ROOT).as_posix()
            bits = rel.split("/")
            folder = bits[1] if rel.startswith("experiments/") else bits[2]
            out.append({"path": p, "rel": rel, "folder": folder, "run": bits[-2],
                        "tag": p.stem, "mtime": st.st_mtime})
    return sorted(out, key=lambda r: -r["mtime"])


def read_json(p):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


# ---- the grids -----------------------------------------------------------------
def grid(title, headers, rows, color, width, note=None):
    if not rows:
        print(f"\n{paint(title, 'bold', color)}  {paint('(none)', 'dim', color)}")
        return
    cols = len(headers)
    w = [len(h) for h in headers]
    for r in rows:
        for i in range(cols):
            w[i] = max(w[i], len(_plain(r[i])))
    over = sum(w) + 3 * cols - 1 - width
    while over > 0:                       # shrink the widest column first
        i = w.index(max(w))
        cut = min(over, w[i] - 8) if w[i] > 8 else 0
        if cut <= 0:
            break
        w[i] -= cut
        over -= cut
    bar = "─┼─".join("─" * x for x in w)
    print(f"\n{paint(title, 'bold', color)}")
    print(" " + " │ ".join(paint(h.ljust(w[i]), "dim", color) for i, h in enumerate(headers)))
    print(" " + bar)
    for r in rows:
        cells = []
        for i, c in enumerate(r):
            plain = _plain(c)
            if len(plain) > w[i]:
                keep = w[i] - 1
                c = c.replace(plain, "…" + plain[-keep:]) if "\033" in c else "…" + plain[-keep:]
                plain = _plain(c)
            cells.append(c + " " * (w[i] - len(plain)))
        print(" " + " │ ".join(cells))
    if note:
        print(" " + paint(note, "dim", color))


def _plain(s):
    return re.sub(r"\033\[[0-9;]*m", "", str(s))


def progress_cell(g, state):
    if state == "PENDING":
        return "queued"
    k, K = len(g["folds_done"]), g["folds_total"]
    ep = f"ep {g['epoch']}" if g["epoch"] is not None else ""
    folds = f"{k}/{K}" if K else (f"{k}/?" if k else "")
    if g["cv"]:
        return f"folds {folds} done"
    cur = f"fold {g['fold']}" if g["fold"] is not None else ""
    return " ".join(x for x in (f"folds {folds}" if folds else "", cur, ep) if x) or "starting"


def eta_cell(g, elapsed):
    k, K = len(g["folds_done"]), g["folds_total"]
    if not (elapsed and K and k and k < K):
        return ""
    return hms(elapsed / k * (K - k))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--all", action="store_true",
                    help="also show finished runs whose read-out is already current")
    ap.add_argument("--days", type=float, default=7, help="result-JSON window (default 7)")
    ap.add_argument("--hours", type=float, default=36, help="sacct window (default 36)")
    ap.add_argument("--user", default=os.environ.get("USER", ""))
    ap.add_argument("--width", type=int,
                    default=int(os.environ.get("COLUMNS") or shutil.get_terminal_size((200, 50)).columns))
    ap.add_argument("--color", choices=("auto", "always", "never"), default="auto")
    ap.add_argument("--every-job", action="store_true",
                    help="include this account's jobs that are not ABR runs")
    ap.add_argument("--cancelled", action="store_true",
                    help="PROBLEMS also lists jobs you cancelled yourself")
    args = ap.parse_args(argv)
    color = args.color == "always" or (args.color == "auto" and sys.stdout.isatty())

    q, done = queue(args.user, only_ours=not args.every_job), recent(args.user, args.hours)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    counts = {}
    for j in q:
        counts[j["state"]] = counts.get(j["state"], 0) + 1
    head_line = "  ".join(f"{paint(k, STATE_COLOR.get(k, 'reset'), color)} {v}"
                          for k, v in sorted(counts.items()))
    print(f"{paint('ABR run status', 'bold', color)}   {stamp}   {head_line or 'queue empty'}")

    # ---- 1. in flight
    rows, by_folder = [], {}
    for j in sorted(q, key=lambda r: (r["state"] != "RUNNING", r["name"])):
        g = parse_log(log_path(j["name"], j["jobid"]), j.get("cmd"))
        folder, run = experiment_of(g["out"], g["run"], g["module"])
        if not g["out"] and not g["run"]:
            # no log yet: SLURM kept the script, not its arguments
            folder, run = "—", j["name"]
        by_folder.setdefault(folder, []).append(j["state"])
        frac = ""
        if g["folds_total"] and len(g["folds_done"]):
            frac = f"{len(g['folds_done']) / g['folds_total']:.0%}"
        rows.append([
            j["jobid"], paint(j["state"][:4], STATE_COLOR.get(j["state"], "reset"), color),
            folder, run, g["tag"] or "—",
            (g["module"] or "").replace("models.", "").replace(".train", ""),
            progress_cell(g, j["state"]), frac,
            f"{g['last_auc']:.4f}" if g["last_auc"] else "",
            f"{g['best_auc']:.4f}" if g["best_auc"] else "",
            hms(j["elapsed"]), hms(j["limit"]), eta_cell(g, j["elapsed"]),
            (j["node"] or j["reason"])[:18],
        ])
    grid("IN FLIGHT", ["job", "st", "experiment", "run", "tag", "runner", "progress",
                       "folds", "val", "best", "elapsed", "limit", "eta*", "where"],
         rows, color, args.width,
         note="eta* extrapolates elapsed/folds-done over the folds left, so early stopping "
              "makes it an estimate; a pending row shows its job name, because SLURM does "
              "not keep a queued job's arguments")

    # ---- 2. results not yet read, and 3. read-out freshness
    files = result_files(args.days)
    nb_cache, unread, fresh = {}, [], []
    for f in files:
        if f["folder"] not in nb_cache:
            nb_cache[f["folder"]] = notebook_time(f["folder"])
        nb_t, nb_dir = nb_cache[f["folder"]]
        stale = nb_t is None or f["mtime"] > nb_t
        if not stale and not args.all:
            continue
        j = read_json(f["path"])
        cv = j.get("cv_auc_mean")
        te = j.get("test_macro_auc", j.get("test", {}).get("auc") if isinstance(j.get("test"), dict) else None)
        unread.append([
            f["folder"], f["run"], f["tag"],
            str(len(j.get("cv_folds", []) or [])),
            f"{cv:.4f}" if isinstance(cv, (int, float)) else "",
            f"{te:.4f}" if isinstance(te, (int, float)) else "",
            f"{j.get('n_params'):,}" if isinstance(j.get("n_params"), int) else "",
            "" if j.get("complete", True) else paint("CUT", "red", color),
            time.strftime("%m-%d %H:%M", time.localtime(f["mtime"])),
            paint("STALE", "yellow", color) if stale else paint("read", "dim", color),
        ])
    grid("NOT YET READ — a result exists and the read-out predates it"
         if not args.all else "RESULTS",
         ["experiment", "run", "tag", "folds", "CV", "TEST", "params", "", "written", "read-out"],
         unread, color, args.width)

    for folder in sorted({f["folder"] for f in files} | set(by_folder)):
        if folder not in nb_cache:
            nb_cache[folder] = notebook_time(folder)
        nb_t, nb_dir = nb_cache[folder]
        mine = [f for f in files if f["folder"] == folder]
        stale_n = sum(1 for f in mine if nb_t is None or f["mtime"] > nb_t)
        states = by_folder.get(folder, [])
        fresh.append([
            folder, str(len(mine)),
            time.strftime("%m-%d %H:%M", time.localtime(max(f["mtime"] for f in mine)))
            if mine else "",
            time.strftime("%m-%d %H:%M", time.localtime(nb_t)) if nb_t else
            paint("no notebook", "yellow", color),
            paint(str(stale_n), "yellow" if stale_n else "dim", color),
            f"{states.count('RUNNING')}R {states.count('PENDING')}P" if states else "",
            (nb_dir.relative_to(ROOT).as_posix() if nb_dir else ""),
        ])
    grid("READ-OUTS", ["experiment", "files", "newest result", "notebook ran",
                       "stale", "queue", "where"], fresh, color, args.width)

    # ---- 4. problems
    bad = []
    skip = ("COMPLETED", "RUNNING", "PENDING") + (() if args.cancelled else ("CANCELLED",))
    live = {j["jobid"] for j in q}
    for j in sorted(done, key=lambda r: r["end"], reverse=True):
        # an id that squeue still has is live; a sacct row for it is stale or,
        # as seen on 2026-11-19, a different job that reused the id
        if j["state"] in skip or j["jobid"] in live:
            continue
        bad.append([j["jobid"], paint(j["state"][:10], "red", color), j["name"],
                    j["exit"], hms(j["elapsed"]), j["end"][-14:], ""])
    for j in q + done:
        if j["state"] not in ("RUNNING", "COMPLETED"):
            continue
        p = log_path(j["name"], j["jobid"])
        if p is None:
            continue
        g = parse_log(p, j.get("cmd"))
        if g["bad"]:
            bad.append([j["jobid"], paint("log", "yellow", color), j["name"], "",
                        hms(j["elapsed"]), "", g["bad"][-1]])
    grid("PROBLEMS", ["job", "kind", "name", "exit", "elapsed", "ended", "log line"],
         bad, color, args.width,
         note="a job can exit 0 after a failure on this cluster, which is why this grid "
              "also reads the logs of COMPLETED jobs; jobs you cancelled are hidden "
              "unless --cancelled, and ids that squeue still has are left out because "
              "sacct can return a recycled id")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
