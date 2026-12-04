"""Reduce one day of Playground episode replays to one compact row per match.

A daily episodes dataset is ~1,700 best-of-3 matches and ~21 GB of JSON. A
census needs a few hundred bytes of each: who played, both 60-card lists, and
who won each game. This keeps that and drops the rest, so a week of the ladder
comes back from Kaggle as a few MB.

    python -X utf8 scripts/census_extract.py --in /kaggle/input/<day> \\
        --date 2026-12-03 --out out/census/2026-12-03.jsonl.gz

Standard library only: it runs unchanged inside a bare Kaggle notebook (see
`census_launch.py`), with no repo payload attached.

Where the fields come from (checked on episode 129212956):
  * `info.TeamNames` and the match `rewards` sit at the top level.
  * Step 0's `visualize` holds every frame of the match. Its first frame's
    `action` is the two deck lists, and each frame's `current` carries `result`,
    -1 while a game is running and then the winning seat, plus `firstPlayer`
    and `turn`.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path


def games_of(frames: list) -> list[dict]:
    """One dict per finished game: winning seat, seat that went first, turns."""
    games: list[dict] = []
    first, last_turn, prev = -1, 0, -1
    for f in frames:
        c = f.get("current") if isinstance(f, dict) else None
        if not c:
            continue
        res = c.get("result", -1)
        if res == -1:
            if prev != -1:          # a new game has started
                first, last_turn = -1, 0
            if c.get("firstPlayer", -1) != -1:
                first = c["firstPlayer"]
            last_turn = max(last_turn, c.get("turn") or 0)
        elif prev == -1:            # this game just ended
            games.append({"w": res, "first": first,
                          "turns": max(last_turn, c.get("turn") or 0)})
        prev = res
    return games


def reduce_episode(path: Path) -> dict | str:
    try:
        d = json.loads(path.read_bytes())
        frames = d["steps"][0][0].get("visualize") or []
        decks = frames[0]["action"] if frames else None
        if not (isinstance(decks, list) and len(decks) == 2
                and all(isinstance(x, list) and len(x) == 60 for x in decks)):
            return f"{path.name}: no 60-card deck lists in step 0"
        info = d.get("info") or {}
        return {
            "ep": int(info.get("EpisodeId") or path.stem),
            "teams": info.get("TeamNames") or [],
            "rewards": d.get("rewards"),
            "statuses": d.get("statuses"),
            "bo": (d.get("configuration") or {}).get("bo"),
            "decks": [sorted(int(c) for c in x) for x in decks],
            "games": games_of(frames),
            "steps": len(d["steps"]),
        }
    except Exception as exc:  # one bad file must not cost the day
        return f"{path.name}: {type(exc).__name__}: {exc}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--date", default="")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = ap.parse_args()

    files = sorted(args.src.rglob("*.json"))
    others = [p for p in args.src.rglob("*") if p.is_file() and p.suffix != ".json"]
    print(f"{len(files)} episode files, {len(others)} other files under {args.src}",
          flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Anything that is not an episode (a manifest with ratings, say) is small
    # and may be what joins a match to a rating, so keep it.
    for p in others:
        shutil.copy2(p, args.out.parent / f"{args.date or 'day'}_{p.name}")

    t0, ok, errs = time.time(), 0, []
    with gzip.open(args.out, "wt", encoding="utf-8") as fh, Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(reduce_episode, files, chunksize=4)):
            if isinstance(row, str):
                errs.append(row)
                continue
            row["date"] = args.date
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
            ok += 1
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(files)}  {time.time() - t0:.0f}s", flush=True)
    print(f"=== {ok} matches written, {len(errs)} skipped, "
          f"{time.time() - t0:.0f}s -> {args.out} ===", flush=True)
    for e in errs[:20]:
        print("  skip", e)
    # Losing more than a few percent of a day would bias the shares; fail loud.
    return 1 if not ok or len(errs) > 0.02 * len(files) else 0


if __name__ == "__main__":
    sys.exit(main())
