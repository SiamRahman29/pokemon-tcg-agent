"""Evaluate a distilled Transformer against its teacher and the rule bots.

Play mode runs this shard's share of every matchup through `arena.py play`
(paired, seat-swapped), one archive per matchup. Summary mode reads every
archive under a directory and prints the Transformer's score per opponent with
a 95% interval, next to the teacher's own score from the teacher games (run 1
only), and the distillation gate: score >= 0.45 against the teacher (frozen
2026-11-24). The hero deck, the teacher and the opponents come from the run in
`scripts/run_config.py` (PTCG_RUN, run1 by default).
With `--distilled`, also plays 1,000 paired matches against that model; a
PPO checkpoint "beats the distillation" when that interval's lower bound is
above 0.5.

    # one shard of four (Kaggle: one process per core)
    python -X utf8 scripts/tx_eval.py --model out/tx_model/model.npz \\
        --shard 0 --shards 4 --out out/tx_eval/s0
    python -X utf8 scripts/tx_eval.py --summarize out/tx_eval

`--agent SPEC` evaluates any arena agent instead of a Transformer, e.g. a BC
candidate for the teacher; with PTCG_TEACHER_NET set to the other candidate the
`teacher` matchup is their head-to-head on the hero deck:

    PTCG_RUN=run2 PTCG_TEACHER_NET=out/policy_pg_all.npz python -X utf8 scripts/tx_eval.py \
        --agent "bc:oger,net=out/policy_pg_oger.npz,noChip,noSpread,noSrc,noWall" \
        --shard 0 --shards 4 --out out/bc_eval/oger/s0
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_config  # noqa: E402

RUN = run_config.get()
DECK = RUN.deck
TEACHER = RUN.teacher_spec
GATE = 0.45
# (tag, opponent spec, opponent deck, paired matches = 2 games each)
MATCHUPS = ([("teacher", TEACHER, DECK, 1000)]
            + [(name, spec, deck, 200) for name, spec, deck, _ in RUN.opponents])
# v5_s2's own score in teacher-v1 (30k games), for comparison (run 1 only).
TEACHER_SCORE = {} if RUN.name != "run1" else {"v10": 0.585, "crustle": 0.784, "alakazam": 0.805, "archaludon": 0.714,
                 "dragapult": 0.814, "iono": 0.742, "abomasnow": 0.472, "lucario": 0.650,
                 "teacher": 0.500}


def resolve(path: str) -> str:
    """A .npz path, a directory holding exactly one model.npz (Kaggle inputs),
    or a glob: a PPO checkpoint is carried by both learner kernels' outputs
    (identical copies), so an eval job attaches both and takes the first."""
    if any(ch in path for ch in "*?["):
        base = Path("/") if Path(path).is_absolute() else ROOT
        found = sorted(base.glob(path.lstrip("/")))
        if not found:
            raise SystemExit(f"{path}: no match")
        return str(found[0])
    p = Path(path) if Path(path).is_absolute() else ROOT / path
    if not p.is_dir():
        return path
    found = sorted(p.rglob("model.npz"))
    if len(found) != 1:
        raise SystemExit(f"{path}: expected one model.npz, found {[str(f) for f in found]}")
    return str(found[0])


def play(args) -> int:
    if args.model:
        args.model = resolve(args.model)
    me = args.agent or f"tx:{args.model}"
    if args.distilled:
        args.distilled = resolve(args.distilled)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    # Which archived agent is the one under test. Needed because in the
    # `distilled` matchup BOTH agents are `tx:` models.
    deck = args.deck or DECK
    (out / "meta.json").write_text(json.dumps(dict(model=me, deck=deck)) + "\n")
    rc = 0
    matchups = list(MATCHUPS)
    if args.distilled:
        matchups.append(("distilled", f"tx:{args.distilled}", DECK, 1000))
    for tag, spec, opp_deck, matches in matchups:
        matches = max(1, round(matches * args.scale))
        n = matches // args.shards + (args.shard < matches % args.shards)
        if n == 0:
            continue
        cmd = [sys.executable, "-X", "utf8", str(ROOT / "scripts/arena.py"), "play",
               me, spec, "--deck-a", deck, "--deck-b", opp_deck,
               "--matches", str(n), "--archive", str(out / f"{tag}.jsonl")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        tail = [l for l in r.stdout.splitlines() if "score=" in l]
        print(f"{tag}: {tail[-1] if tail else r.stderr[-400:]}", flush=True)
        rc |= r.returncode
    return rc


def summarize(args) -> int:
    tally: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
    decks: set[str] = set()
    for f in sorted((ROOT / args.summarize).rglob("*.jsonl")):
        tag = f.stem
        meta = json.loads((f.parent / "meta.json").read_text())
        model = meta["model"]
        decks.add(meta.get("deck", DECK))
        for line in f.open():
            r = json.loads(line)
            me = 0 if r["agent0"].startswith(model + "#") else 1
            if not r[f"agent{me}"].startswith(model + "#"):
                raise SystemExit(f"{f}: neither agent is {model}")
            t = tally[tag]
            t[0] += 0.5 if r["winner"] == 2 else float(r["winner"] == me)
            t[1] += 1
    rows = []
    print(f"{'opponent':<12}{'games':>7}{'tx score':>10}   95% CI          teacher")
    for tag in [m[0] for m in MATCHUPS] + ["distilled"]:
        if tag not in tally:
            continue
        s, n = tally[tag]
        p = s / n
        z = 1.96
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        rows.append(dict(opponent=tag, games=n, score=p, lo=centre - half, hi=centre + half))
        print(f"{tag:<12}{n:>7}{p:>10.3f}   [{centre - half:.3f}, {centre + half:.3f}]"
              f"   {TEACHER_SCORE.get(tag, float('nan')):.3f}")
    gate = next((r for r in rows if r["opponent"] == "teacher"), None)
    if decks - {DECK}:
        # Common arena: a model on another deck. Its `teacher` row is a cross-deck
        # matchup, not the distillation gate.
        print(f"\ncommon arena: {', '.join(sorted(decks))} on {RUN.name}'s pool (no gate)")
    elif gate:
        verdict = "PASS" if gate["score"] >= GATE else "FAIL"
        print(f"\ngate: score vs the teacher {gate['score']:.3f} over {gate['games']} games, "
              f"bar {GATE} -> {verdict}")
    (ROOT / args.summarize / "summary.json").write_text(json.dumps(rows, indent=2) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="exported .npz (repo-relative or absolute), or a directory holding one")
    ap.add_argument("--agent", help="evaluate this arena spec instead of a tx model")
    ap.add_argument("--deck", help="deck the agent under test plays (default: the run's hero "
                    "deck). Opponents keep their own decks, so a model from another run "
                    "can be ranked on this run's pool: the common arena.")
    ap.add_argument("--distilled", help="also play this .npz head-to-head (PPO checkpoints)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply every matchup's match count (smoke tests)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--out", help="this shard's archive directory")
    ap.add_argument("--summarize", help="directory of archives to summarize")
    a = ap.parse_args()
    if a.summarize:
        return summarize(a)
    if not ((a.model or a.agent) and a.out):
        ap.error("--model (or --agent) and --out are required to play")
    return play(a)


if __name__ == "__main__":
    sys.exit(main())
