"""Run the PPO chain on Kaggle CPU notebooks, from this machine (polling only).

Two modes:

  sessions (`--parallel 0`): session k is kernel `ptcg-ppo-s{k:03d}`, one
      notebook that collects and learns in a loop for ~11 h, then the next
      session resumes from its output.

  parallel (`--parallel K`): every cycle runs as K collector notebooks
      (`ptcg-ppo-col{j}`, each plays 1/K of the cycle's games from the current
      state) and then one learner notebook that attaches the state and all K
      rollouts and runs the update. Learners alternate between
      `ptcg-ppo-learn-a` and `-b`, so each attaches the other's output. The
      PPO algorithm is the same as in a session; only the games are spread
      over more cores.

After each session or learner this pulls only the small files (state,
history, evaluation summaries, candidates, logs) to `out/kaggle_out/` and
prints the cycle reached. Stops at `--until-cycle`, on a notebook that fails
twice, or (with `--stop-on-candidate`) when a checkpoint beats the distilled
model. Submitting is left to a person.

    python -X utf8 scripts/ppo_chain.py --parallel 4 \\
        --source siamrahman29/ptcg-ppo-s001 --until-cycle 300

A new run uses its own `--prefix` (run 2: `ppo2`, kernels `ptcg-ppo2-*`, state
under out/kaggle_out/ppo2-par/), and starts from its seed kernel:

    python -X utf8 scripts/ppo_chain.py --parallel 4 --prefix ppo2 \
        --source siamrahman29/ptcg-ppo2-seed --until-cycle 60

or, for a service that must survive reboots from the first cycle on,
`--source auto --seed siamrahman29/ptcg-ppo2-seed`: the seed is used only
while the run has no finished learner.

Overlapped (`--overlap`, with --parallel): cycle c's learner and the
collectors for cycle c+1 run at the same time. The collectors play with the
newest finished model, so the learner trains on rollouts one update old (PPO's
clipped ratio is taken against the policy that played them, and the learner
audits them against that saved model). Two collector sets, `col{j}` and
`col{j}b`, take turns, so one set's finished output feeds the learner while the
other set plays. A cycle then costs max(collect, learn) instead of the sum. The
learners skip the evaluation games (checkpoints every 20 cycles go to the
common arena). Kaggle allows 5 CPU sessions: use --parallel 4 with a CPU
learner; with --learner-gpu, 5 collectors fit, and a CPU fallback learner waits
for a free session.

After a reboot, `--source auto` resumes from whichever learner holds the
latest finished cycle, waiting for one that is still running, and reuses
collectors that already finished that cycle. `scripts/systemd/ppo-chain.service`
runs it that way. A lock file keeps two controllers from running together.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "siamrahman29"
CODE_DS = f"{USER}/ptcg-teacher-code"
# Kernel-name stem of a chain: kernels are ptcg-{JOB}-col{j} / -learn-{a,b} /
# -s{k}, local state is out/kaggle_out/{JOB}-par, the lock {JOB}_chain.lock.
# Run 1 used "ppo"; a new run takes its own (--prefix) so `--source auto`
# can never pick up another run's learners.
JOB = "ppo"
# Time limits (s). Normal: collectors ~10 min, learner ~10 min, eval learner ~45.
COLLECT_LIMIT = 45 * 60
LEARN_LIMIT = 40 * 60
EVAL_EXTRA = 90 * 60
# A fresh seed's first learner also calibrates the learning rate (one trial
# update per --rates value) before its real update.
CALIBRATE_EXTRA = 60 * 60
# A GPU learner still QUEUED after this long runs on CPU instead: Kaggle's GPU
# queue has held one for 40+ min. A GPU saves ~18 min per cycle (run 3: learn
# 3.4 min on GPU, 22 on CPU), so a wait longer than a few minutes only adds to
# the CPU fallback's time; GPU learners that start do so within ~1 min.
GPU_QUEUE_LIMIT = 4 * 60
SMALL = r"ppo_state\.json|history\.jsonl|summary\.json|candidates|checkpoints|\.log$|logs/"


def log(msg: str) -> None:
    print(f"{time.strftime('%m-%d %H:%M:%S')} {msg}", flush=True)


def sh(cmd: list[str], timeout: int = 600) -> str:
    """Run a command and return its output. The Kaggle CLI can block forever on
    a dropped connection (one status call hung 4 h), so it gets a timeout; the
    callers treat the empty answer as UNKNOWN and poll again."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout} s: {' '.join(cmd[:4])}"
    return (r.stdout or "") + (r.stderr or "")


# Kernels seen QUEUED or RUNNING since their latest push: only for those is a
# COMPLETE the new version's. Shared by every wait, so a kernel polled while
# another is awaited (wait's `watch`) is not taken for one never started.
SEEN: set[str] = set()


def status(slug: str) -> str:
    out = sh(["kaggle", "kernels", "status", f"{USER}/{slug}"], timeout=120)
    for word in ("COMPLETE", "ERROR", "CANCEL", "RUNNING", "QUEUED"):
        if word in out:
            if word in ("QUEUED", "RUNNING"):
                SEEN.add(slug)
            return word
    return "UNKNOWN: " + out.strip()[-200:]


def push(job: str, inputs: list[str], cmd: str, gpu: bool = False, tries: int = 5) -> str:
    """Push a new version of kernel `ptcg-{job}` (on a GPU machine with `gpu`);
    retry transient API failures. With `tries` < 5 a failure returns "" instead
    of exiting (a GPU push can fail on the 2-session cap: the caller uses CPU)."""
    args = [sys.executable, "-X", "utf8", str(ROOT / "scripts/kaggle/launch.py"), "push",
            "--job", job, "--shards", "1", "--out-flag=--output", "--code-ds", CODE_DS,
            "--cmd", cmd, "--collect", "out/ppo0,out/logs"]
    for src in inputs:
        args += ["--kernel-input", src]
    if gpu:
        args.append("--gpu")
    for attempt in range(tries):
        out = sh(args)
        if "successfully pushed" in out:
            SEEN.discard(f"ptcg-{job}")
            return f"ptcg-{job}"
        log(f"push {job} failed (attempt {attempt + 1}): {out.strip()[-300:]}")
        if attempt + 1 < tries:
            time.sleep(60 * (attempt + 1))
    if tries < 5:
        return ""
    raise SystemExit(f"could not push {job}")


def wait(slugs: list[str], poll: int, seen_timeout: int = 900,
         limit: float | None = None, queue_limit: float | None = None,
         watch: list[str] = ()) -> dict[str, str]:
    """Wait until every kernel finishes. A just-pushed kernel can still report
    its PREVIOUS version's COMPLETE for a short while, so a final status only
    counts after the kernel has been seen QUEUED or RUNNING (or after
    `seen_timeout` seconds). A kernel still unfinished after `limit` seconds
    ends as TIMEOUT: a notebook can hang in RUNNING until Kaggle's 12 h cutoff.
    One never seen RUNNING after `queue_limit` seconds ends as QUEUE_TIMEOUT.
    `watch` kernels are polled too, only to note that they started: collectors
    that finish while the learner is awaited then count without `seen_timeout`."""
    t0 = time.time()
    started: dict[str, float] = {}
    final: dict[str, str] = {}
    while len(final) < len(slugs):
        for s in slugs:
            if s in final:
                continue
            st = status(s)
            if st == "RUNNING" and s not in started:
                started[s] = time.time()
                if queue_limit is not None:
                    log(f"{s} started after {(started[s] - t0) / 60:.1f} min in the queue")
            if (queue_limit is not None and s not in started and st == "QUEUED"
                    and time.time() - t0 > queue_limit):
                final[s] = "QUEUE_TIMEOUT"
                continue
            elif st in ("COMPLETE", "ERROR", "CANCEL") and (
                    s in SEEN or time.time() - t0 > seen_timeout):
                final[s] = st
        for s in watch:
            if s not in SEEN:
                status(s)
        if limit is not None and time.time() - t0 > limit:
            final.update({s: "TIMEOUT" for s in slugs if s not in final})
        if len(final) < len(slugs):
            time.sleep(poll)
    return final


def pull(slug: str, dest: Path) -> dict:
    shutil.rmtree(dest, ignore_errors=True)  # a stale state file must not be read back
    dest.mkdir(parents=True)
    sh(["kaggle", "kernels", "output", f"{USER}/{slug}", "-p", str(dest),
        "--file-pattern", SMALL])
    states = list(dest.rglob("ppo_state.json"))
    return json.loads(states[0].read_text()) if states else {}


def prune_checkpoints(latest: Path) -> None:
    """Every pull carries all checkpoints so far (~4 MB each); keep only the
    copies in `latest`, or 120 cycles would hold ~1.2 GB of duplicates."""
    if not any(latest.rglob("checkpoints/*.npz")):
        return
    for old in latest.parent.glob("c[0-9]*"):
        if old != latest:
            for f in old.rglob("checkpoints/*.npz"):
                f.unlink()


def last_history(dest: Path) -> dict:
    hist = list(dest.rglob("history.jsonl"))
    lines = hist[0].read_text().splitlines() if hist else []
    return json.loads(lines[-1]) if lines else {}


def latest_learner(stale_minutes: float, seed: str = "") -> str:
    """The learner whose finished output holds the highest cycle (waits up to
    `stale_minutes` for a running one first, then treats it as hung). Used
    after a restart, when the last source is unknown. A run with no finished
    learner yet starts from `seed`, so one service line covers its first start."""
    best, best_cycle = "", -1
    for side in "ab":
        slug = f"ptcg-{JOB}-learn-{side}"
        st0 = status(slug)
        if st0.startswith("UNKNOWN"):    # never pushed: a new run
            continue
        if st0 == "QUEUED":    # e.g. a GPU learner abandoned for CPU: no output yet
            log(f"{slug} is queued; skipping it")
            continue
        st = wait([slug], 60, seen_timeout=0, limit=stale_minutes * 60)[slug]
        if st == "TIMEOUT":
            log(f"{slug} still running after {stale_minutes:g} min; treating it as hung")
        if st != "COMPLETE":
            continue
        cycle = pull(slug, ROOT / f"out/kaggle_out/{JOB}-par/auto" / side).get("cycle")
        if cycle is not None and cycle > best_cycle:
            best, best_cycle = f"{USER}/{slug}", cycle
    if not best and seed:
        log(f"no finished learner yet; starting from the seed {seed}")
        return seed
    if not best:
        raise SystemExit("no finished learner to resume from")
    return best


def collectors_ready(state: dict, k: int) -> bool:
    """True when all K collectors already finished this state's cycle, so a
    restarted controller can go straight to the learner. The learner still
    checks cycle and model hash; a mismatch there falls back to collecting."""
    slugs = [f"ptcg-{JOB}-col{j}" for j in range(k)]
    if any(status(s).startswith("UNKNOWN") for s in slugs):   # never pushed: a new run
        return False
    if any(v != "COMPLETE" for v in wait(slugs, 60, seen_timeout=0).values()):
        return False
    for j, slug in enumerate(slugs):
        dest = ROOT / f"out/kaggle_out/{JOB}-par/auto" / f"col{j}"
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        sh(["kaggle", "kernels", "output", f"{USER}/{slug}", "-p", str(dest),
            "--file-pattern", r"part\d+\.json"])
        metas = [json.loads(f.read_text()) for f in dest.rglob("part*.json")]
        if not any(m["shard"] == j and m["shards"] == k and m["cycle"] == state.get("cycle")
                   for m in metas):
            return False
    return True


def run_parallel(a) -> int:
    reuse = a.source == "auto"
    source = latest_learner(a.stale_minutes, a.seed) if reuse else a.source
    k = a.parallel
    learner = 0
    if source.split("/")[-1].startswith(f"ptcg-{JOB}-learn-"):
        learner = 1 if source.endswith("-a") else 0
    st = wait([source.split("/")[-1]], a.poll, seen_timeout=0)[source.split("/")[-1]]
    if st != "COMPLETE":
        log(f"source {source} ended {st}; chain not started")
        return 1
    state = pull(source.split("/")[-1], ROOT / f"out/kaggle_out/{JOB}-par/source")
    log(f"source {source} at cycle {state.get('cycle')}")
    if (state.get("cycle") or 0) >= a.until_cycle:
        log(f"already at cycle {state.get('cycle')} (until {a.until_cycle}); chain done")
        return 0
    reuse = reuse and collectors_ready(state, k)
    while True:
        c0 = time.time()
        cycle = state.get("cycle")
        collect = (f"scripts/ppo_session.py --role collect --shards {k} --resume /kaggle/input "
                   f"--output out/ppo{{i}} --games {a.games} {a.extra}").strip()
        if reuse:
            slugs = [f"ptcg-{JOB}-col{j}" for j in range(k)]
            log(f"cycle {cycle}: reusing {k} finished collectors")
        else:
            slugs = [push(f"{JOB}-col{j}", [source],
                          collect.replace("--shards", f"--shard {j} --shards"))
                     for j in range(k)]
            log(f"cycle {cycle}: {k} collectors pushed")
        # Reused collectors were already checked finished on this cycle, so their
        # COMPLETE counts at once (the 15-min guard is for just-pushed versions).
        done = wait(slugs, a.poll, limit=COLLECT_LIMIT, seen_timeout=0 if reuse else 900)
        for retry in range(2):
            failed = [s for s, v in done.items() if v != "COMPLETE"]
            if not failed:
                break
            log(f"collectors failed: {failed}; retry {retry + 1}")
            for s in failed:
                j = int(s.rsplit("col", 1)[1])
                push(f"{JOB}-col{j}", [source],
                     collect.replace("--shards", f"--shard {j} --shards"))
            done.update(wait(failed, a.poll, limit=COLLECT_LIMIT))
        if any(v != "COMPLETE" for v in done.values()):
            log(f"collectors failed twice: {done}; chain stopped")
            return 1
        t_col = time.time() - c0
        name = f"{JOB}-learn-{'ab'[learner]}"
        learn = (f"scripts/ppo_session.py --role learn --resume /kaggle/input "
                 f"--output out/ppo{{i}} --games {a.games} {a.extra}").strip()
        # The update runs on a GPU machine; the CPU-bound evaluation games do
        # not (the learner saves the checkpoint for the common arena instead).
        learn_gpu = f"{learn} --device cuda --no-eval"
        inputs = [source] + [f"{USER}/{s}" for s in slugs]
        # An evaluation cycle's CPU learner also plays ~4,600 games (~45 min).
        eval_cycle = ((cycle or 0) + 1) % 20 == 0
        limit = (LEARN_LIMIT + (CALIBRATE_EXTRA if not cycle else 0))
        cpu_limit = limit + (EVAL_EXTRA if eval_cycle else 0)
        if a.learner_gpu:
            slug = push(name, inputs, learn_gpu, gpu=True, tries=2)
            st = (wait([slug], a.poll, limit=limit, queue_limit=GPU_QUEUE_LIMIT)[slug]
                  if slug else "PUSH_FAILED")
            if st != "COMPLETE":
                # Queued too long, or the GPU push failed (the 2-session cap holds
                # abandoned queued versions): this cycle's learner runs on CPU.
                log(f"GPU learner {st}; running cycle {(cycle or 0) + 1}'s learner on CPU")
                slug = push(name, inputs, learn)
                st = wait([slug], a.poll, limit=cpu_limit)[slug]
        else:
            slug = push(name, inputs, learn)
            st = wait([slug], a.poll, limit=cpu_limit)[slug]
        if st != "COMPLETE" and reuse:
            log(f"{slug} ended {st} on reused rollouts; collecting afresh")
            reuse = False
            continue
        reuse = False
        if st != "COMPLETE":
            # A GPU learner that failed or sat queued retries on a CPU machine,
            # which always starts; the result is the same update.
            log(f"{slug} ended {st}; retrying once" + (" on CPU" if a.learner_gpu else ""))
            slug = push(name, inputs, learn)
            st = wait([slug], a.poll, limit=cpu_limit)[slug]
        dest = ROOT / f"out/kaggle_out/{JOB}-par" / f"c{(cycle or 0) + 1:04d}"
        new = pull(slug, dest) if st == "COMPLETE" else {}
        if st != "COMPLETE" or new.get("cycle") is None:
            log(f"{slug} ended {st}; chain stopped")
            return 1
        prune_checkpoints(dest)
        h = last_history(dest)
        log(f"cycle {new['cycle']} done in {(time.time() - c0) / 60:.1f} min "
            f"(collect {t_col / 60:.1f}, learn {(time.time() - c0 - t_col) / 60:.1f}); "
            f"kl {h.get('heldout_global_approximate_kl', float('nan')):.4f} "
            f"lr {new.get('learning_rate')}")
        if "eval" in h:
            log("eval: " + json.dumps({o: v["score"] for o, v in h["eval"].items()}))
        if h.get("checkpoint"):
            log(f"checkpoint cycle{new['cycle']:04d}.npz saved for the common arena "
                f"({dest}/**/checkpoints)")
        # The state (with candidates/) carries over, so only this cycle's line counts.
        if h.get("candidate"):
            log(f"CANDIDATE beats the distilled model at cycle {new['cycle']}")
            if a.stop_on_candidate:
                return 0
        if new["cycle"] >= a.until_cycle:
            log(f"reached cycle {new['cycle']}; chain done")
            return 0
        state, source, learner = new, f"{USER}/{slug}", 1 - learner


def set_slugs(k: int, side: int) -> list[str]:
    """Collector set 0 is `col{j}` (the non-overlapped chain's), set 1 `col{j}b`."""
    return [f"ptcg-{JOB}-col{j}{'b' if side else ''}" for j in range(k)]


def set_cycle(k: int, side: int) -> int | None:
    """The cycle every collector of a set finished, or None (missing, failed, mixed)."""
    slugs = set_slugs(k, side)
    if any(status(s).startswith("UNKNOWN") for s in slugs):
        return None
    if any(v != "COMPLETE" for v in wait(slugs, 60, seen_timeout=0).values()):
        return None
    cycles = set()
    for j, slug in enumerate(slugs):
        dest = ROOT / f"out/kaggle_out/{JOB}-par/auto" / f"set{side}col{j}"
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        sh(["kaggle", "kernels", "output", f"{USER}/{slug}", "-p", str(dest),
            "--file-pattern", r"part\d+\.json"])
        metas = [json.loads(f.read_text()) for f in dest.rglob("part*.json")]
        ok = [m for m in metas if m["shard"] == j and m["shards"] == k]
        if not ok:
            return None
        cycles.add(ok[0]["cycle"])
    return cycles.pop() if len(cycles) == 1 else None


def run_overlap(a) -> int:
    """Overlapped parallel chain: learner(c) runs beside collectors(c+1)."""
    source = latest_learner(a.stale_minutes, a.seed) if a.source == "auto" else a.source
    k = a.parallel
    learner = 0
    if source.split("/")[-1].startswith(f"ptcg-{JOB}-learn-"):
        learner = 1 if source.endswith("-a") else 0
    st = wait([source.split("/")[-1]], a.poll, seen_timeout=0)[source.split("/")[-1]]
    if st != "COMPLETE":
        log(f"source {source} ended {st}; chain not started")
        return 1
    state = pull(source.split("/")[-1], ROOT / f"out/kaggle_out/{JOB}-par/source")
    log(f"source {source} at cycle {state.get('cycle')} (overlapped)")
    if (state.get("cycle") or 0) >= a.until_cycle:
        log(f"already at cycle {state.get('cycle')} (until {a.until_cycle}); chain done")
        return 0
    collect = (f"scripts/ppo_session.py --role collect --shards {k} --resume /kaggle/input "
               f"--output out/ppo{{i}} --games {a.games} {a.extra}").strip()
    learn = (f"scripts/ppo_session.py --role learn --overlap --no-eval --resume /kaggle/input "
             f"--output out/ppo{{i}} --games {a.games} {a.extra}").strip()

    def push_set(side: int, src: str) -> list[str]:
        return [push(s.removeprefix("ptcg-"), [src],
                     collect.replace("--shards", f"--shard {j} --shards"))
                for j, s in enumerate(set_slugs(k, side))]

    def finish_set(side: int, slugs: list[str], src: str, done: dict) -> bool:
        for retry in range(2):
            failed = [s for s, v in done.items() if v != "COMPLETE"]
            if not failed:
                return True
            log(f"collectors failed: {failed}; retry {retry + 1}")
            for s in failed:
                j = set_slugs(k, side).index(s)
                push(s.removeprefix("ptcg-"), [src],
                     collect.replace("--shards", f"--shard {j} --shards"))
            done.update(wait(failed, a.poll, limit=COLLECT_LIMIT))
        return all(v == "COMPLETE" for v in done.values())

    # Rollouts for the first learner: a finished set on this cycle or the one
    # before (after a restart), else one collection round with nothing beside it.
    cycle = state.get("cycle") or 0
    ready = None
    if a.source == "auto":
        for side in (0, 1):
            c = set_cycle(k, side)
            if c is not None and (c == cycle or (c == cycle - 1 and state.get("calibrated"))):
                if ready is None or c > ready[1]:
                    ready = (side, c)
    if ready is None:
        slugs = push_set(0, source)
        log(f"cycle {cycle}: {k} collectors pushed (bootstrap, set 0)")
        if not finish_set(0, slugs, source, wait(slugs, a.poll, limit=COLLECT_LIMIT)):
            log("bootstrap collectors failed twice; chain stopped")
            return 1
        ready = (0, cycle)
    else:
        log(f"cycle {cycle}: reusing collector set {ready[0]} (played cycle {ready[1]})")
    fed = ready[0]
    while True:
        c0 = time.time()
        cycle = state.get("cycle") or 0
        play = 1 - fed
        col_slugs = push_set(play, source)
        name = f"{JOB}-learn-{'ab'[learner]}"
        inputs = [source] + [f"{USER}/{s}" for s in set_slugs(k, fed)]
        limit = LEARN_LIMIT + (CALIBRATE_EXTRA if not state.get("calibrated") else 0)
        gpu = a.learner_gpu
        slug = push(name, inputs, f"{learn} --device cuda", gpu=True, tries=2) if gpu else ""
        if gpu and not slug:
            log("GPU learner push failed; using CPU")
            gpu = False
        if not gpu:
            slug = push(name, inputs, learn)
        log(f"cycle {cycle}: learner {slug} ({'GPU' if gpu else 'CPU'}) on set {fed}, "
            f"collectors set {play} on cycle {cycle}")
        # The learner and this round's collectors finish independently.
        lst = wait([slug], a.poll, limit=limit,
                   queue_limit=GPU_QUEUE_LIMIT if gpu else None, watch=col_slugs)[slug]
        if lst != "COMPLETE" and gpu:
            log(f"GPU learner {lst}; running cycle {cycle + 1}'s learner on CPU")
            slug = push(name, inputs, learn)
            lst = wait([slug], a.poll, limit=limit, watch=col_slugs)[slug]
        if lst != "COMPLETE":
            log(f"{slug} ended {lst}; retrying once on CPU")
            slug = push(name, inputs, learn)
            lst = wait([slug], a.poll, limit=limit, watch=col_slugs)[slug]
        t_learn = time.time() - c0
        cdone = wait(col_slugs, a.poll, limit=COLLECT_LIMIT, seen_timeout=900)
        if not finish_set(play, col_slugs, source, cdone):
            log(f"collectors failed twice: {cdone}; chain stopped")
            return 1
        dest = ROOT / f"out/kaggle_out/{JOB}-par" / f"c{cycle + 1:04d}"
        new = pull(slug, dest) if lst == "COMPLETE" else {}
        if lst != "COMPLETE" or new.get("cycle") is None:
            log(f"{slug} ended {lst}; chain stopped")
            return 1
        prune_checkpoints(dest)
        h = last_history(dest)
        log(f"cycle {new['cycle']} done in {(time.time() - c0) / 60:.1f} min "
            f"(learn {t_learn / 60:.1f}, collectors waited "
            f"{max(0.0, time.time() - c0 - t_learn) / 60:.1f}); lag {h.get('rollout_lag')} "
            f"kl {h.get('heldout_global_approximate_kl', float('nan')):.4f} "
            f"lr {new.get('learning_rate')}")
        if h.get("checkpoint"):
            log(f"checkpoint cycle{new['cycle']:04d}.npz saved for the common arena "
                f"({dest}/**/checkpoints)")
        if new["cycle"] >= a.until_cycle:
            log(f"reached cycle {new['cycle']}; chain done")
            return 0
        state, source, learner, fed = new, f"{USER}/{slug}", 1 - learner, play


def run_sessions(a) -> int:
    k = a.first
    source = a.init_kernel if k == 1 else f"{USER}/ptcg-{JOB}-s{k - 1:03d}"
    while True:
        flag = "--init" if k == 1 else "--resume"
        slug = push(f"{JOB}-s{k:03d}", [source],
                    f"scripts/ppo_session.py {flag} /kaggle/input --output out/ppo{{i}} "
                    f"--max-hours {a.hours} --games {a.games}")
        log(f"session {k} launched ({slug})")
        s = wait([slug], a.poll)[slug]
        dest = ROOT / "out" / "kaggle_out" / f"ppo-s{k:03d}"
        state = pull(slug, dest)
        cycle = state.get("cycle")
        log(f"session {k} {s}: cycle {cycle}")
        if s != "COMPLETE" or cycle is None:
            log("session failed; chain stopped")
            return 1
        if list(dest.rglob("candidates/*.npz")):
            log(f"CANDIDATE beats the distilled model at cycle {cycle}")
            if a.stop_on_candidate:
                return 0
        if cycle >= a.until_cycle:
            log(f"reached cycle {cycle}; chain done")
            return 0
        source = f"{USER}/{slug}"
        k += 1


def main() -> int:
    global JOB, CODE_DS
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parallel", type=int, default=0,
                    help="collector notebooks per cycle (0 = one-notebook sessions)")
    ap.add_argument("--source", default="",
                    help="parallel: kernel whose output holds the state to continue from, "
                         "or `auto` for the learner with the highest finished cycle")
    ap.add_argument("--seed", default="",
                    help="parallel, with --source auto: the seed kernel to start from "
                         "while the run has no finished learner (run 2: ptcg-ppo2-seed)")
    ap.add_argument("--init-kernel", default=f"{USER}/ptcg-tx-train-v1",
                    help="sessions: kernel whose output holds the distilled model.pt")
    ap.add_argument("--first", type=int, default=1, help="sessions: session number to start at")
    ap.add_argument("--until-cycle", type=int, default=300)
    ap.add_argument("--games", type=int, default=5000, help="games per cycle")
    ap.add_argument("--hours", type=float, default=11.0, help="sessions: per-session budget")
    ap.add_argument("--poll", type=int, default=30, help="seconds between status checks")
    ap.add_argument("--stop-on-candidate", action="store_true")
    ap.add_argument("--stale-minutes", type=float,
                    default=float(os.environ.get("PPO_STALE_MINUTES", 150)),
                    help="auto: a learner still running after this long counts as hung "
                         "(env PPO_STALE_MINUTES)")
    ap.add_argument("--extra", default="",
                    help="parallel: extra ppo_session.py flags for every notebook (smoke tests)")
    ap.add_argument("--prefix", default="ppo",
                    help="kernel-name stem: ptcg-<prefix>-col0.. / -learn-a/b; also names "
                         "the local state dir and lock (run 1: ppo, run 2: ppo2)")
    ap.add_argument("--code-ds", default=CODE_DS, help="owner/slug of the code dataset")
    ap.add_argument("--overlap", action="store_true",
                    help="parallel: run each cycle's learner beside the next cycle's collectors "
                         "(two collector sets; the learner trains on rollouts one update old)")
    ap.add_argument("--learner-gpu", action="store_true",
                    help="parallel: run each learner's update on a GPU notebook (collectors "
                         "stay on CPU); evaluation cycles save a checkpoint instead of playing")
    a = ap.parse_args()
    JOB, CODE_DS = a.prefix, a.code_ds
    if a.parallel:
        if not a.source:
            ap.error("--parallel needs --source")
        # One controller at a time: a second one would push the same notebooks.
        lock = open(ROOT / f"out/kaggle_out/{JOB}_chain.lock", "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            log("another controller holds the lock; exiting")
            return 0
        return run_overlap(a) if a.overlap else run_parallel(a)
    return run_sessions(a)


if __name__ == "__main__":
    sys.exit(main())
