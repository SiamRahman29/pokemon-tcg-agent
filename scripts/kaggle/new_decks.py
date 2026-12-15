#!/usr/bin/env python
"""Bring new hero decks from a replay corpus to PPO seeds on Kaggle, unattended.

For each `--deck N:TAG:ARCHETYPE` (run N in run_config, BC net
out/policy_pg_TAG.npz, census label ARCHETYPE):

  1. wait for the corpus kernel (build_policy_dataset --archetype-tag);
  2. bc-TAG-v1 on a GPU: filter_corpus --archetype, train_policy (the
     bc-draga-v1 recipe). Kaggle reports these jobs as ERROR (exit 64: the
     filtered shards are not collected, on purpose), so success is the net in
     the output, not the status;
  3. once every net is in out/, repack the code dataset (one repack for all);
  4. teacher-vN: 4 x 7,500 teacher games on a GPU notebook's CPUs (the 5 CPU
     sessions belong to the PPO chain);
  5. scripts/kaggle/distill_pipeline.py --run N: extract, distill, seed.

    python -X utf8 scripts/kaggle/new_decks.py --corpus ptcg-pds-pg-v2 \\
        --deck "6:hydra:Hydrapple ex" --deck "7:banette:Banette"
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import ppo_chain as pc  # noqa: E402  (status / wait / sh / log)

PY = [sys.executable, "-X", "utf8"]
LAUNCH = PY + [str(ROOT / "scripts/kaggle/launch.py"), "push"]


def push_retry(args: list[str], job: str) -> str:
    """Push until it is accepted (a GPU push can hit the 2-session cap). After a
    restart a job already QUEUED, RUNNING or finished is not pushed again."""
    st = pc.status(f"ptcg-{job}")
    if not st.startswith("UNKNOWN"):
        pc.log(f"{job}: already {st}; not pushed again")
        return f"ptcg-{job}"
    while True:
        out = pc.sh(args)
        if "successfully pushed" in out:
            pc.SEEN.discard(f"ptcg-{job}")
            pc.log(f"{job}: pushed")
            return f"ptcg-{job}"
        pc.log(f"push {job} failed: {out.strip()[-300:]}")
        time.sleep(300)


def repack(decks) -> None:
    out = pc.sh(PY + [str(ROOT / "scripts/kaggle/pack.py"), "--slug", "ptcg-teacher-code",
                      "--push", "--message", "new decks: " + ", ".join(t for _, t, _ in decks)],
                timeout=1800)
    if "Upload successful" not in out and "successfully" not in out.lower():
        pc.log(f"repack failed: {out.strip()[-400:]}")
        raise SystemExit(1)
    while "ready" not in pc.sh(["kaggle", "datasets", "status", pc.CODE_DS]).lower():
        time.sleep(30)
    pc.log("code dataset repacked and ready")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="corpus kernel slug (no owner)")
    ap.add_argument("--deck", action="append", required=True, help="N:TAG:ARCHETYPE")
    ap.add_argument("--poll", type=int, default=120)
    a = ap.parse_args()
    decks = [d.split(":", 2) for d in a.deck]
    pc.JOB = "newdecks"

    st = pc.status(a.corpus)
    if st != "COMPLETE":
        st = pc.wait([a.corpus], a.poll, limit=12 * 3600)[a.corpus]
    pc.log(f"{a.corpus}: {st}")
    if st != "COMPLETE":
        return 1

    bc = {}
    todo = [d for d in decks if not (ROOT / "out" / f"policy_pg_{d[1]}.npz").exists()]
    for n, tag, arch in todo:
        bc[tag] = push_retry(LAUNCH + [
            "--job", f"bc-{tag}-v1", "--shards", "1", "--gpu", "--code-ds", pc.CODE_DS,
            "--kernel-input", f"{pc.USER}/{a.corpus}", "--out-flag=--out",
            "--collect", "out/bcnet,out/logs",
            "--cmd", f'scripts/filter_corpus.py --ds /kaggle/input --archetype "{arch}" '
                     f"--out out/pds_{tag}{{i}}",
            "--then", f"scripts/train_policy.py --ds out/pds_{tag}0 --epochs 12 --bs 1024 "
                      "--loss listwise --state-h 512,256 --head-h 256,128 --pool --seed 2 "
                      f"--device cuda --max-hours 11 --out out/bcnet/policy_pg_{tag}.npz"],
            f"bc-{tag}-v1")
    done = pc.wait(list(bc.values()), a.poll, limit=12 * 3600) if bc else {}
    for n, tag, arch in todo:
        dest = ROOT / "out/kaggle_out" / f"bc-{tag}-v1"
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        pc.sh(["kaggle", "kernels", "output", f"{pc.USER}/{bc[tag]}", "-p", str(dest)])
        nets = list(dest.rglob(f"policy_pg_{tag}.npz"))
        log = "".join(p.read_text(errors="replace") for p in dest.glob("*.log"))
        top1 = [l for l in log.replace("\\n", "\n").splitlines() if "val_top1" in l][-1:]
        pc.log(f"bc-{tag}-v1: {done[bc[tag]]}, net {'found' if nets else 'MISSING'} {top1}")
        if not nets:
            return 1
        shutil.copy(nets[0], ROOT / "out" / f"policy_pg_{tag}.npz")

    if all(not pc.status(f"ptcg-teacher-v{n}").startswith("UNKNOWN") for n, _, _ in decks):
        pc.log("teacher jobs already pushed: no repack")
    else:
        repack(decks)

    for n, tag, arch in decks:
        push_retry(LAUNCH + [
            "--job", f"teacher-v{n}", "--shards", "4", "--gpu", "--code-ds", pc.CODE_DS,
            "--collect", "out/teacher,out/logs",
            "--cmd", f"PTCG_RUN=run{n} scripts/teacher_games.py --mix wide --games 7500 "
                     "--shard {i} --report 500 --archive out/teacher/s{i}.jsonl.gz"],
            f"teacher-v{n}")
    procs = [subprocess.Popen(PY + ["-u", str(ROOT / "scripts/kaggle/distill_pipeline.py"),
                                    "--run", n],
                              stdout=open(ROOT / f"out/kaggle_out/distill{n}.log", "a"),
                              stderr=subprocess.STDOUT, cwd=ROOT)
             for n, _, _ in decks]
    pc.log(f"distill pipelines started for runs {[n for n, _, _ in decks]}")
    rcs = [p.wait() for p in procs]
    pc.log(f"distill pipelines done: {rcs}")
    return max(rcs)


if __name__ == "__main__":
    sys.exit(main())
