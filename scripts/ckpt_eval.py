"""Evaluate each PPO checkpoint as the chain saves it, on Kaggle or locally.

    python -X utf8 scripts/ckpt_eval.py --prefix ppo3 --run run3 \
        --distilled-kernel siamrahman29/ptcg-tx-train-v3 \
        --distilled out/tx_model_v3/out/tx_model0/model.npz

Every --poll seconds this looks for checkpoints the chain controller pulled
(out/kaggle_out/<prefix>-par/c*/**/checkpoints/cycleNNNN.npz) and evaluates
each one not yet under out/arena/<prefix>/cNNNN/ with `tx_eval` at --scale
(0.5: 1,000 games against the teacher and the distilled model, 200 against
each other opponent), using the C++ forward pass (TX_BACKEND=native).

Each eval first goes to a Kaggle GPU notebook, `ptcg-<prefix>-eval-cNNNN`:
its CPUs play the games, so it adds sessions next to the chain's 5 CPU ones
and spends only GPU quota the CPU learners leave unused. The job attaches both
learner kernels (each carries every checkpoint) and the distillation kernel.
If the push fails (the 2-session GPU cap) or the job is still queued after
--queue-minutes, it runs on this machine instead with --local-shards
processes. A queued job cannot be cancelled from the CLI; one that starts
later only writes to its own kernel and is ignored.

Results: out/arena/<prefix>/cNNNN/{s*/,summary.json,summary.txt}, and one
line per eval in out/arena/<prefix>/evals.log. A checkpoint is flagged when
its head-to-head interval against the distilled model is above 0.5.
Submitting stays a person's decision.
"""

from __future__ import annotations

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
USER = "siamrahman29"


def log(path: Path, msg: str) -> None:
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with path.open("a") as f:
        f.write(line + "\n")


def sh(cmd: list[str], timeout: int = 600, env: dict | None = None) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout} s"
    return (r.stdout or "") + (r.stderr or "")


def status(slug: str) -> str:
    out = sh(["kaggle", "kernels", "status", f"{USER}/{slug}"], timeout=120)
    for word in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if word in out:
            return word
    return "UNKNOWN"


def checkpoints(prefix: str) -> dict[int, Path]:
    """Cycle -> a local copy of every checkpoint the chain has pulled."""
    found = {}
    for p in sorted((ROOT / f"out/kaggle_out/{prefix}-par").glob("c*/**/checkpoints/cycle*.npz")):
        m = re.fullmatch(r"cycle(\d+)\.npz", p.name)
        if m:
            found[int(m.group(1))] = p
    return found


def eval_args(a, model: str, distilled: str) -> str:
    return f"--model {model} --distilled {distilled} --scale {a.scale}"


def on_kaggle(a, cycle: int, dest: Path, events: Path) -> bool:
    """Run the eval as a Kaggle GPU-notebook job; True when its results are in dest."""
    job = f"{a.prefix}-eval-c{cycle:04d}"
    model = f"/kaggle/input/notebooks/{USER}/ptcg-{a.prefix}-learn-*/out/ppo0/state/checkpoints/cycle{cycle:04d}.npz"
    # No distilled kernel: --distilled is a repo path the code dataset carries
    # (e.g. a frozen out/arena_models/ model, the baseline of a resumed chain).
    distilled = (f"/kaggle/input/notebooks/{a.distilled_kernel}/out/tx_model0/model.npz"
                 if a.distilled_kernel else a.distilled)
    cmd = (f"TX_BACKEND=native PTCG_RUN={a.run} scripts/tx_eval.py {eval_args(a, model, distilled)} "
           f"--shard {{i}} --shards {a.kaggle_shards} --out out/tx_eval/s{{i}}")
    push = [sys.executable, "-X", "utf8", str(ROOT / "scripts/kaggle/launch.py"), "push",
            "--job", job, "--shards", str(a.kaggle_shards), "--gpu", "--out-flag=--out",
            "--code-ds", a.code_ds, "--cmd", cmd,
            "--then", f"PTCG_RUN={a.run} scripts/tx_eval.py --summarize out/tx_eval",
            "--collect", "out/tx_eval,out/logs",
            "--kernel-input", f"{USER}/ptcg-{a.prefix}-learn-a",
            "--kernel-input", f"{USER}/ptcg-{a.prefix}-learn-b"]
    if a.distilled_kernel:
        push += ["--kernel-input", a.distilled_kernel]
    slug = f"ptcg-{job}"
    if status(slug) == "QUEUED":
        # Left queued by an earlier run of this watcher: a second push would
        # only queue behind it (and count against the 2-session GPU cap).
        log(events, f"cycle {cycle}: {slug} is still queued from before; running locally")
        return False
    out = sh(push)
    if "successfully pushed" not in out:
        log(events, f"cycle {cycle}: Kaggle push failed ({out.strip()[-160:]}); running locally")
        return False
    log(events, f"cycle {cycle}: pushed {slug} (GPU notebook)")
    t0, started = time.time(), False
    while True:
        time.sleep(60)
        st = status(slug)
        started |= st == "RUNNING"
        if st in ("COMPLETE", "ERROR", "CANCEL"):
            break
        if not started and time.time() - t0 > a.queue_minutes * 60:
            log(events, f"cycle {cycle}: {slug} still queued after {a.queue_minutes} min; running locally")
            return False
        if time.time() - t0 > 4 * 3600:
            log(events, f"cycle {cycle}: {slug} not done after 4 h; running locally")
            return False
    if st != "COMPLETE":
        log(events, f"cycle {cycle}: {slug} ended {st}; running locally")
        return False
    tmp = dest.with_name(dest.name + ".pull")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    sh(["kaggle", "kernels", "output", f"{USER}/{slug}", "-p", str(tmp)], timeout=1800)
    shards = sorted(tmp.glob("out/tx_eval/s*"))
    if not shards:
        log(events, f"cycle {cycle}: {slug} produced no archives; running locally")
        return False
    dest.mkdir(parents=True, exist_ok=True)
    for s in shards:
        shutil.move(str(s), dest / s.name)
    shutil.rmtree(tmp, ignore_errors=True)
    log(events, f"cycle {cycle}: {slug} done in {(time.time() - t0) / 60:.0f} min")
    return True


def locally(a, cycle: int, path: Path, dest: Path, events: Path) -> bool:
    env = dict(os.environ, TX_BACKEND="native", PTCG_RUN=a.run)
    dest.mkdir(parents=True, exist_ok=True)
    # Our own copy: the chain deletes older pulls' checkpoint copies as new
    # cycles arrive (every ~7 min), and each matchup reloads the model.
    own = dest / path.name
    shutil.copyfile(path, own)
    model = str(own.relative_to(ROOT))
    t0 = time.time()
    procs = []
    for i in range(a.local_shards):
        shutil.rmtree(dest / f"s{i}", ignore_errors=True)
        cmd = [sys.executable, "-X", "utf8", str(ROOT / "scripts/tx_eval.py"),
               *eval_args(a, model, a.distilled).split(),
               "--shard", str(i), "--shards", str(a.local_shards),
               "--out", str((dest / f"s{i}").relative_to(ROOT))]
        f = (dest / f"log{i}.txt").open("w")
        procs.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT), f))
    rc = 0
    for p, f in procs:
        rc |= p.wait()
        f.close()
    log(events, f"cycle {cycle}: local eval {'done' if rc == 0 else f'FAILED rc={rc}'} "
                f"in {(time.time() - t0) / 60:.0f} min")
    return rc == 0


def summarize(a, cycle: int, dest: Path, events: Path) -> None:
    env = dict(os.environ, PTCG_RUN=a.run)
    out = sh([sys.executable, "-X", "utf8", str(ROOT / "scripts/tx_eval.py"),
              "--summarize", str(dest.relative_to(ROOT))], env=env)
    (dest / "summary.txt").write_text(out)
    rows = {r["opponent"]: r for r in json.loads((dest / "summary.json").read_text())}
    bits = [f"{k} {rows[k]['score']:.3f} [{rows[k]['lo']:.3f}, {rows[k]['hi']:.3f}]"
            for k in ("teacher", "distilled", *a.watch) if k in rows]
    flag = "  ** beats the distilled model **" if rows.get("distilled", {}).get("lo", 0) > 0.5 else ""
    log(events, f"cycle {cycle}: " + "; ".join(bits) + flag)
    w = weighted(a.run, rows)
    if w:
        log(events, f"cycle {cycle}: weighted pool score {w[0]:.3f} [{w[1]:.3f}, {w[2]:.3f}] "
                    f"over {w[3]}")


def weighted(run: str, rows: dict) -> tuple | None:
    """The opponent-weighted score (run_config weights; for panel9 the ladder
    shares) with a normal 95% interval from each matchup's own variance."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_config
    opp = {n: w for n, _, _, w in run_config.get(run).opponents if n in rows}
    if not opp:
        return None
    tot = sum(opp.values())
    mean = sum(w * rows[n]["score"] for n, w in opp.items()) / tot
    var = sum((w / tot) ** 2 * rows[n]["score"] * (1 - rows[n]["score"]) / rows[n]["games"]
              for n, w in opp.items())
    return mean, mean - 1.96 * var ** 0.5, mean + 1.96 * var ** 0.5, ",".join(sorted(opp))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prefix", default="ppo3")
    ap.add_argument("--run", default="run3")
    ap.add_argument("--distilled-kernel", default=f"{USER}/ptcg-tx-train-v3",
                    help="kernel whose output holds out/tx_model0/model.npz; empty: --distilled is a path the code dataset carries")
    ap.add_argument("--distilled", default="out/tx_model_v3/out/tx_model0/model.npz",
                    help="local copy of the same model, for local evals")
    ap.add_argument("--code-ds", default=f"{USER}/ptcg-teacher-code")
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--kaggle-shards", type=int, default=4)
    ap.add_argument("--local-shards", type=int, default=6)
    ap.add_argument("--queue-minutes", type=float, default=10,
                    help="GPU queue wait before running locally (a local half-scale eval takes ~10 min)")
    ap.add_argument("--watch", nargs="*", default=["tx_grimmsnarl", "tx_ogerpon"],
                    help="opponents echoed in the one-line result")
    ap.add_argument("--no-kaggle", action="store_true", help="always evaluate locally")
    ap.add_argument("--from-cycle", type=int, default=0,
                    help="skip checkpoints before this cycle (evaluate only the later ones)")
    ap.add_argument("--poll", type=int, default=300)
    ap.add_argument("--once", action="store_true", help="evaluate what is there, then exit")
    a = ap.parse_args()

    base = ROOT / f"out/arena/{a.prefix}"
    base.mkdir(parents=True, exist_ok=True)
    events = base / "evals.log"
    failures: dict[int, int] = {}
    while True:
        for cycle, path in sorted(checkpoints(a.prefix).items()):
            dest = base / f"c{cycle:04d}"
            if (cycle < a.from_cycle or (dest / "summary.json").exists()
                    or failures.get(cycle, 0) >= 2):
                continue
            ok = (not a.no_kaggle) and on_kaggle(a, cycle, dest, events)
            if not ok and not locally(a, cycle, path, dest, events):
                failures[cycle] = failures.get(cycle, 0) + 1
                if failures[cycle] >= 2:
                    log(events, f"cycle {cycle}: failed twice; skipped until a restart")
                continue
            summarize(a, cycle, dest, events)
        if a.once:
            return 0
        time.sleep(a.poll)


if __name__ == "__main__":
    sys.exit(main())
