#!/usr/bin/env python
"""Population PPO in turns: each opponent deck trains for a turn, is frozen
into every pool, and the next deck trains against it.

User, 2026-12-15: build the opponent decks up first (Lucario, Ogerpon refresh,
Excadrill, Hydrapple, Banette), giving PPO cycles to each in turns, because a
pool of BC pilots and one-off models has nothing left to teach. User,
2026-12-16: Dragapult joins from round 2, first, since the decks and it
strengthen each other.

A turn runs scripts/ppo_chain.py for one deck (all 5 CPU sessions) until its
cycle reaches the turn's target (a multiple of 20, where the learner saves a
checkpoint), with `--repool RUN --mix v2` on every learner so the chain trains
against run_config's current pool. Then the checkpoint is copied to
out/arena_models/pop_<tag>.npz (run_config adds it to every other deck's pool)
and the code dataset is repacked, so the next turn's chain plays it.

A deck whose seed is not ready yet (its distillation still running) is skipped
for the round and retried after the next deck. Progress lives in
out/kaggle_out/population.json, so a restart resumes the turn in progress
with the same target; frozen copies are also kept in out/pop_history/.

    python -X utf8 scripts/population.py --turn 40 --rounds 3
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import ppo_chain as pc  # noqa: E402  (status / sh / log)

# (tag, chain prefix, run, seed kernel, cycle the seed holds), in turn order
DECKS = [
    ("dragapult", "ppo3", "run9", "ptcg-ppo3-learn-b", 236),
    ("lucario", "ppo4", "run4", "ptcg-ppo4-seed", 0),
    ("ogerpon", "ppo8", "run8", "ptcg-ppo2-learn-a", 60),
    ("excadrill", "ppo5", "run5", "ptcg-ppo5-seed", 0),
    ("hydrapple", "ppo6", "run6", "ptcg-ppo6-seed", 0),
    ("banette", "ppo7", "run7", "ptcg-ppo7-seed", 0),
    ("crustle", "ppo10", "run10", "ptcg-ppo10-seed", 0),
]
# A deck that joins later sits out the rounds before. Dragapult (user,
# 2026-12-16) goes first from round 2, so the other five train against its
# new version within the round.
# Crustle (run 10, user 2026-12-19) first gets a catch-up turn of its own
# (--only crustle), checked on the panel before round 3.
FIRST_ROUND = {"dragapult": 2, "crustle": 3}
# A deck's version before its first turn here, kept as tx_<tag>_prev when that
# turn freezes (Dragapult's run 3 model was in every pool as tx_dragapult).
PREV_SEED = {"dragapult": "run3_c0220.npz"}
STATE = ROOT / "out/kaggle_out/population.json"
PY = [sys.executable, "-u", "-X", "utf8"]


def load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"cycle": {}, "turn": None,
                                                                  "round": 1, "done": []}


def save(st: dict) -> None:
    STATE.write_text(json.dumps(st, indent=1) + "\n")


def checkpoint(prefix: str, cycle: int) -> Path | None:
    hits = sorted((ROOT / f"out/kaggle_out/{prefix}-par").glob(
        f"c*/**/checkpoints/cycle{cycle:04d}.npz"))
    return hits[-1] if hits else None


def repack(msg: str) -> bool:
    out = pc.sh(PY + [str(ROOT / "scripts/kaggle/pack.py"), "--slug", "ptcg-teacher-code",
                      "--push", "--message", msg], timeout=1800)
    if "Upload successful" not in out:
        pc.log(f"repack failed: {out.strip()[-300:]}")
        return False
    for _ in range(120):
        if "ready" in pc.sh(["kaggle", "datasets", "status", pc.CODE_DS]).lower():
            return True
        time.sleep(30)
    pc.log("code dataset not ready after 1 h")
    return False


def turn(a, st: dict, tag: str, prefix: str, run: str, seed: str, start: int) -> bool:
    if st["turn"] and st["turn"]["prefix"] == prefix:
        target = st["turn"]["target"]          # resuming the turn in progress
    else:
        cur = st["cycle"].get(prefix, start)
        target = (cur + a.turn + 19) // 20 * 20
        st["turn"] = {"prefix": prefix, "target": target}
        save(st)
    pc.log(f"round {st['round']}: {tag} ({prefix}) to cycle {target}")
    log = open(ROOT / f"out/kaggle_out/{prefix}_par.log", "a")
    cmd = PY + [str(ROOT / "scripts/ppo_chain.py"), "--parallel", "4", "--prefix", prefix,
                "--source", "auto", "--seed", f"{pc.USER}/{seed}", "--until-cycle", str(target),
                "--overlap", "--extra", f"--repool {run} --mix v2"]
    # A chain also exits when its pushes hit the 5-CPU-session cap (another job
    # holding a session, e.g. a corpus build), so allow ~3 h of retries.
    for attempt in range(12):
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT).returncode
        if rc == 0:
            break
        pc.log(f"{prefix} chain exited {rc} (attempt {attempt + 1}); retrying in 5 min")
        time.sleep(300)
    else:
        pc.log(f"{prefix}: chain failed 12 times; skipping {tag} this round")
        st["turn"] = None
        save(st)
        return False
    ck = checkpoint(prefix, target)
    if ck is None:
        pc.log(f"{prefix}: no cycle{target:04d}.npz checkpoint pulled; {tag} not frozen")
    else:
        (ROOT / "out/pop_history").mkdir(exist_ok=True)
        shutil.copy(ck, ROOT / f"out/pop_history/{tag}_c{target:04d}.npz")
        models = ROOT / "out/arena_models"
        # The version this one replaces stays in the pools as tx_<tag>_prev.
        cur = models / f"pop_{tag}.npz"
        if cur.exists() or tag in PREV_SEED:
            shutil.copy(cur if cur.exists() else models / PREV_SEED[tag],
                        models / f"pop_{tag}_prev.npz")
        if st["round"] == 1:                  # round-1 models form the fixed panel
            shutil.copy(ck, models / f"panel_{tag}_r1.npz")
        shutil.copy(ck, cur)
        pc.log(f"froze {tag} cycle {target} as out/arena_models/pop_{tag}.npz")
        if not repack(f"population: {tag} cycle {target}"):
            return False
    st["cycle"][prefix] = target
    st["turn"] = None
    save(st)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--turn", type=int, default=40, help="PPO cycles per deck per turn")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", metavar="TAG",
                    help="run one turn of this deck outside the rounds (a catch-up), once")
    a = ap.parse_args()
    st = load()
    if a.only:
        deck = next(d for d in DECKS if d[0] == a.only)
        if a.only in st.setdefault("solo", []):
            pc.log(f"{a.only}: catch-up turn already done")
            return 0
        while pc.status(deck[3]) != "COMPLETE":
            pc.log(f"{a.only}: seed {deck[3]} not ready")
            time.sleep(600)
        if not turn(a, st, *deck):
            return 1
        st["solo"].append(a.only)
        save(st)
        pc.log(f"{a.only}: catch-up turn done at cycle {st['cycle'][deck[1]]}")
        return 0
    while st["round"] <= a.rounds:
        pending = [d for d in DECKS if d[0] not in st["done"]
                   and st["round"] >= FIRST_ROUND.get(d[0], 1)]
        # The turn in progress (after a restart) goes first.
        if st["turn"]:
            pending.sort(key=lambda d: d[1] != st["turn"]["prefix"])
        progressed = False
        while pending:
            tag, prefix, run, seed, start = pending.pop(0)
            if pc.status(seed) != "COMPLETE":
                pc.log(f"{tag}: seed {seed} not ready; later this round")
                if pending:
                    pending.insert(1, (tag, prefix, run, seed, start))
                    continue
                time.sleep(600)
                pending.append((tag, prefix, run, seed, start))
                continue
            if not turn(a, st, tag, prefix, run, seed, start):
                if st["turn"]:
                    return 1                  # repack failed: stop, keep the turn
            st["done"].append(tag)
            save(st)
            progressed = True
        if progressed:
            pc.log(f"round {st['round']} done: {st['cycle']}")
        st["round"] += 1
        st["done"] = []
        save(st)
    pc.log("all rounds done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
