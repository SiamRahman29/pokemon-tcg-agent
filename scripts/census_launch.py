"""Run `census_extract.py` on Kaggle, one CPU notebook per day of episodes.

A day of Playground episodes is ~21 GB of JSON, too big for this machine, so
each day is reduced where it already lives: a notebook attaches that day's
public dataset, runs the extractor and leaves `<date>.jsonl.gz` as its output.
The days run in parallel and fail separately.

    python -X utf8 scripts/census_launch.py push --dates 2026-11-27..2026-12-03
    python -X utf8 scripts/census_launch.py status --dates 2026-11-27..2026-12-03
    python -X utf8 scripts/census_launch.py pull --dates 2026-11-27..2026-12-03

Output lands in out/census/<date>/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "out" / "kaggle_jobs" / "census"
OUT = ROOT / "out" / "census"
USER = "siamrahman29"
DAY_DS = "kaggle/the-pokemon-company-ptcg-ai-battle-challenge-playground-episodes-{date}"

RUNNER_TAIL = '''

# --- appended by census_launch.py ---
if __name__ == "__main__":
    # Kaggle has mounted datasets both at /kaggle/input/<slug> and under
    # /kaggle/input/datasets/..., so find the episodes instead of guessing.
    src = next((p.parent for p in Path("/kaggle/input").rglob("*.json")), None)
    if src is None:
        sys.exit("no episode JSON under /kaggle/input")
    sys.argv = [sys.argv[0], "--in", str(src), "--date", {date!r},
                "--out", "/kaggle/working/{date}.jsonl.gz"]
    sys.exit(main())
'''


BATCH_TAIL = '''

# --- appended by census_launch.py (batch of days) ---
if __name__ == "__main__":
    import glob
    DATES = {dates!r}
    failed = []
    for date in DATES:
        pats = [f"/kaggle/input/*episodes-{{date}}", f"/kaggle/input/*/*/*episodes-{{date}}",
                f"/kaggle/input/*/*episodes-{{date}}"]
        src = next((p for pat in pats for p in glob.glob(pat)), None)
        if src is None:
            print(f"!!! {{date}}: dataset not mounted", flush=True)
            failed.append(date)
            continue
        sys.argv = [sys.argv[0], "--in", src, "--date", date,
                    "--out", f"/kaggle/working/{{date}}.jsonl.gz"]
        try:
            rc = main()
        except Exception as exc:  # one bad day must not cost the batch
            print(f"!!! {{date}}: {{type(exc).__name__}}: {{exc}}", flush=True)
            rc = 1
        if rc:
            failed.append(date)
    print(f"=== batch done, failed: {{failed or 'none'}} ===", flush=True)
    sys.exit(1 if failed else 0)
'''


def parse_dates(spec: str) -> list[str]:
    out: list[str] = []
    for part in spec.split(","):
        if ".." in part:
            a, b = (dt.date.fromisoformat(x) for x in part.split(".."))
            out += [(a + dt.timedelta(days=i)).isoformat() for i in range((b - a).days + 1)]
        else:
            out.append(dt.date.fromisoformat(part).isoformat())
    return out


def slug(date: str) -> str:
    return f"ptcg-census-{date}"


def push(dates: list[str]) -> int:
    src = (ROOT / "scripts" / "census_extract.py").read_text(encoding="utf-8")
    # The extractor ends in its own `if __name__ == "__main__"` block; drop it so
    # the appended one, which knows the Kaggle paths, is the only entry point.
    body = src[: src.rindex('if __name__ == "__main__":')]
    rc = 0
    for date in dates:
        d = STAGE / date
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.py").write_text(body + RUNNER_TAIL.format(date=date), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/{slug(date)}",
            "title": slug(date),
            "code_file": "run.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": False,
            "enable_internet": False,
            "dataset_sources": [DAY_DS.format(date=date)],
            "competition_sources": [],
            "kernel_sources": [],
        }, indent=2), encoding="utf-8")
        r = subprocess.run(["kaggle", "kernels", "push", "-p", str(d)],
                           capture_output=True, text=True)
        print(f"{date}: {(r.stdout or r.stderr).strip().splitlines()[-1]}")
        rc |= r.returncode
    return rc


def status(dates: list[str]) -> int:
    for date in dates:
        r = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{slug(date)}"],
                           capture_output=True, text=True)
        print(f"{date}: {(r.stdout or r.stderr).strip().splitlines()[-1]}")
    return 0


def pull(dates: list[str]) -> int:
    rc = 0
    for date in dates:
        dest = OUT / date
        dest.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(["kaggle", "kernels", "output", f"{USER}/{slug(date)}",
                            "-p", str(dest)], capture_output=True, text=True)
        got = sorted(p.name for p in dest.iterdir())
        print(f"{date}: {got}")
        rows = dest / f"{date}.jsonl.gz"
        if not rows.exists() or not gz_ok(rows):
            print((r.stdout or r.stderr).strip())
            rc = 1
    return rc


def kernel_state(date: str) -> str:
    r = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{slug(date)}"],
                       capture_output=True, text=True)
    s = (r.stdout or r.stderr).upper()
    for word in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if word in s:
            return word
    return "UNKNOWN"


def queue(dates: list[str], slots: int = 5, poll: int = 60) -> int:
    """Run every date, `slots` notebooks at a time (Kaggle's batch CPU cap is 5).

    A date whose rows are already pulled is skipped, so the queue can be
    restarted at any point. Prints one line per event, for a log or a monitor.
    """
    import time
    todo = [d for d in dates if not (OUT / d / f"{d}.jsonl.gz").exists()]
    running: list[str] = []
    failed: list[str] = []
    print(f"queue: {len(todo)} of {len(dates)} dates to run", flush=True)
    while todo or running:
        for d in list(running):
            st = kernel_state(d)
            if st == "COMPLETE":
                running.remove(d)
                ok = pull([d]) == 0
                print(f"done {d} {'pulled' if ok else 'PULL FAILED'}", flush=True)
                if not ok:
                    failed.append(d)
            elif st in ("ERROR", "CANCEL"):
                running.remove(d)
                failed.append(d)
                print(f"FAILED {d}: {st}", flush=True)
        while todo and len(running) < slots:
            d = todo[0]
            if push([d]) != 0:
                break           # the session cap is full; try again next poll
            todo.pop(0)
            running.append(d)
            print(f"pushed {d} ({len(todo)} waiting)", flush=True)
        if todo or running:
            time.sleep(poll)
    print(f"queue finished: {len(dates) - len(failed)} ok, failed: {failed or 'none'}", flush=True)
    return 1 if failed else 0


def batches(dates: list[str], n: int) -> list[list[str]]:
    k, r = divmod(len(dates), n)
    out, i = [], 0
    for j in range(n):
        size = k + (j < r)
        if size:
            out.append(dates[i:i + size])
        i += size
    return out


def batch_slug(chunk: list[str]) -> str:
    return f"ptcg-census-b{chunk[0].replace('-', '')}-{chunk[-1][5:].replace('-', '')}"


def push_batches(dates: list[str], n: int = 5, poll: int = 60) -> int:
    """Split `dates` into `n` notebooks that each work through their days in turn.

    Nothing local is needed once they are pushed, so the machine can sleep.
    A push refused by Kaggle's 5-session cap is retried every `poll` seconds.
    """
    import time
    src = (ROOT / "scripts" / "census_extract.py").read_text(encoding="utf-8")
    body = src[: src.rindex('if __name__ == "__main__":')]
    for chunk in batches(dates, n):
        name = batch_slug(chunk)
        d = STAGE / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.py").write_text(body + BATCH_TAIL.format(dates=chunk), encoding="utf-8")
        (d / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{USER}/{name}", "title": name, "code_file": "run.py",
            "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": False, "enable_internet": False,
            "dataset_sources": [DAY_DS.format(date=x) for x in chunk],
            "competition_sources": [], "kernel_sources": [],
        }, indent=2), encoding="utf-8")
        while True:
            r = subprocess.run(["kaggle", "kernels", "push", "-p", str(d)], capture_output=True, text=True)
            msg = (r.stdout or r.stderr).strip().splitlines()[-1]
            if "successfully pushed" in msg:
                print(f"pushed {name}: {chunk[0]}..{chunk[-1]} ({len(chunk)} days)", flush=True)
                break
            if "session count" not in msg:
                print(f"PUSH FAILED {name}: {msg}", flush=True)
                return 1
            time.sleep(poll)
    return 0


def pull_batches(dates: list[str], n: int = 5) -> int:
    """Pull batch notebooks' outputs and file each day under out/census/<date>/."""
    import shutil
    import tempfile
    rc = 0
    for chunk in batches(dates, n):
        name = batch_slug(chunk)
        st = kernel_state_slug(name)
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["kaggle", "kernels", "output", f"{USER}/{name}", "-p", tmp],
                           capture_output=True, text=True)
            got = []
            for date in chunk:
                files = [p for p in Path(tmp).iterdir() if p.name.startswith(date)]
                rows = Path(tmp) / f"{date}.jsonl.gz"
                # A Kaggle 502 during download leaves an HTML error page under
                # the real file name; only a file that decompresses counts.
                if rows.exists() and gz_ok(rows):
                    (OUT / date).mkdir(parents=True, exist_ok=True)
                    for p in files:
                        shutil.copy2(p, OUT / date / p.name)
                    got.append(date)
            for p in Path(tmp).glob("*.log"):
                shutil.copy2(p, OUT / f"{name}.log")
        missing = [x for x in chunk if x not in got]
        print(f"{name} [{st}]: {len(got)}/{len(chunk)} days" + (f", missing {missing}" if missing else ""))
        rc |= bool(missing)
    return rc


def gz_ok(path: Path) -> bool:
    import gzip
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(1 << 20):
                pass
        return True
    except (OSError, EOFError):
        return False


def kernel_state_slug(name: str) -> str:
    r = subprocess.run(["kaggle", "kernels", "status", f"{USER}/{name}"], capture_output=True, text=True)
    s = (r.stdout or r.stderr).upper()
    return next((w for w in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED") if w in s), "UNKNOWN")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("push", "status", "pull", "queue", "push-batch", "pull-batch"))
    ap.add_argument("--batches", type=int, default=5)
    ap.add_argument("--dates", required=True,
                    help="YYYY-MM-DD, a range A..B, or a comma list of either")
    args = ap.parse_args()
    dates = parse_dates(args.dates)
    if args.mode == "push-batch":
        return push_batches(dates, args.batches)
    if args.mode == "pull-batch":
        return pull_batches(dates, args.batches)
    return {"push": push, "status": status, "pull": pull, "queue": queue}[args.mode](dates)


if __name__ == "__main__":
    sys.exit(main())
