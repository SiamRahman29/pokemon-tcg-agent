#!/usr/bin/env python
"""Take a run from teacher games to a PPO seed on Kaggle, unattended.

    teacher-vN (already pushed) -> tx-extract-vN (CPU) -> tx-train-vN (GPU,
    then tx_export --check) -> ppoN-seed (CPU, then tx_native_check)

Each stage is the same job as run 3's (out/kaggle_jobs/*-v3), with PTCG_RUN
set to run N. Every stage runs on a GPU notebook (extract and seed use only its
CPUs): the 5 CPU sessions belong to the population PPO chain. A stage that does not end COMPLETE stops the pipeline. A GPU
push refused by the 2-session cap is retried every 5 min; with --free-gpu a
still-QUEUED kernel of that name (e.g. a TPU probe) is deleted to make room.

    python -X utf8 scripts/kaggle/distill_pipeline.py --run 4 --free-gpu ptcg-tpu-probe3
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import ppo_chain as pc  # noqa: E402  (status / wait / sh / log)


def push(job: str, inputs: list[str], cmd: str, then: str, collect: str,
         gpu: bool = False) -> tuple[str, str]:
    args = [sys.executable, "-X", "utf8", str(ROOT / "scripts/kaggle/launch.py"), "push",
            "--job", job, "--shards", "1", "--out-flag=--output", "--code-ds", pc.CODE_DS,
            "--cmd", cmd, "--collect", collect]
    if then:
        args += ["--then", then]
    for src in inputs:
        args += ["--kernel-input", f"{pc.USER}/{src}"]
    if gpu:
        args.append("--gpu")
    out = pc.sh(args)
    if "successfully pushed" in out:
        pc.SEEN.discard(f"ptcg-{job}")
        return f"ptcg-{job}", ""
    return "", out.strip()[-300:]


def stage(job: str, inputs: list[str], cmd: str, then: str, collect: str, a,
          gpu: bool = False) -> bool:
    # Resume after a restart (the machine was off): a stage already COMPLETE
    # is done; one QUEUED or RUNNING is awaited, not pushed again.
    st0 = pc.status(f"ptcg-{job}")
    if st0 == "COMPLETE":
        pc.log(f"{job}: already COMPLETE")
        return True
    if st0 in ("QUEUED", "RUNNING"):
        pc.log(f"{job}: already {st0}; waiting")
        st = pc.wait([f"ptcg-{job}"], a.poll, limit=12 * 3600)[f"ptcg-{job}"]
        pc.log(f"{job}: {st}")
        return st == "COMPLETE"
    while True:
        slug, err = push(job, inputs, cmd, then, collect, gpu)
        if slug:
            break
        pc.log(f"push {job} failed: {err}")
        if gpu and "GPU session" in err and a.free_gpu and pc.status(a.free_gpu) == "QUEUED":
            pc.sh(["kaggle", "kernels", "delete", f"{pc.USER}/{a.free_gpu}", "-y"])
            pc.log(f"deleted queued {a.free_gpu} to free a GPU session")
            a.free_gpu = None
        time.sleep(300)
    pc.log(f"{job}: pushed{' (GPU)' if gpu else ''}")
    st = pc.wait([slug], a.poll, limit=12 * 3600)[slug]
    pc.log(f"{job}: {st}")
    return st == "COMPLETE"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--free-gpu", default=None,
                    help="a kernel to delete if it is still QUEUED when a GPU push is refused")
    a = ap.parse_args()
    n, run = a.run, f"run{a.run}"
    pc.JOB = f"distill{n}"
    teacher = f"ptcg-teacher-v{n}"
    # Pushed by hand before this runs, so no stale-status race: a COMPLETE at
    # the start is this version's; otherwise mark it seen and wait.
    st = pc.status(teacher)
    if st != "COMPLETE":
        st = pc.wait([teacher], a.poll, limit=12 * 3600)[teacher]
    pc.log(f"teacher-v{n}: {st}")
    if st != "COMPLETE":
        return 1
    if not stage(f"tx-extract-v{n}", [teacher],
                 f"PTCG_RUN={run} scripts/tx_extract.py --input /kaggle/input --workers 4 "
                 "--archetypes --output out/tx_data{i}", "", "out/tx_data0,out/logs", a,
                 gpu=True):
        return 1
    if not stage(f"tx-train-v{n}", [f"ptcg-tx-extract-v{n}", teacher],
                 f"PTCG_RUN={run} scripts/tx_train.py --data /kaggle/input --output out/tx_model{{i}} "
                 "--device cuda --epochs 6 --value-weight 0.05 --max-hours 10 --log-every 1000",
                 f"PTCG_RUN={run} scripts/tx_export.py --checkpoint out/tx_model0/model.pt "
                 "--output out/tx_model0/model.npz --games /kaggle/input --check 500",
                 "out/tx_model0,out/logs", a, gpu=True):
        return 1
    if not stage(f"ppo{n}-seed", [f"ptcg-tx-train-v{n}", teacher],
                 f"scripts/ppo_session.py --init /kaggle/input --run {run} --output out/ppo{{i}} "
                 "--max-cycles 0",
                 "scripts/tx_native_check.py --model /kaggle/input --games /kaggle/input "
                 "--positions 1000", "out/ppo0,out/logs", a, gpu=True):
        return 1
    # A local copy of the distilled model, for local-fallback checkpoint evals.
    pc.sh(["kaggle", "kernels", "output", f"{pc.USER}/ptcg-tx-train-v{n}", "-p",
           str(ROOT / f"out/tx_model_v{n}"), "--file-pattern", r"out/tx_model0/model\.npz"])
    pc.log(f"{run}: seed ready at {pc.USER}/ppo{n}-seed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
