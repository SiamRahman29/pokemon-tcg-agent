"""What our own submissions meet on the ladder: the opponents' decks at our rating.

The census feed only carries matches between highly rated agents (median ~1,280),
so it says little about the field an agent at ~700 is matched against. Every
ladder match our submissions played can be downloaded, though, and the first
frame of each replay holds both 60-card lists. This pulls each replay, keeps
the census_extract row (teams, decks, games, result) and deletes the ~15 MB
JSON straight away.

    python -X utf8 scripts/own_episodes.py pull 59960798 59960790
    python -X utf8 scripts/own_episodes.py report 59960798 59960790

Rows go to out/own_episodes/<submission>.jsonl (appended; episodes already
there are skipped). Our team is the seat named OUR_TEAM.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import census_extract as ce  # noqa: E402

OUT = ROOT / "out/own_episodes"
OUR_TEAM = "Scio"


def episodes(sub: str) -> list[str]:
    r = subprocess.run(["kaggle", "competitions", "episodes", sub, "--csv"],
                       capture_output=True, text=True, timeout=300)
    rows = list(csv.DictReader(io.StringIO(r.stdout)))
    return [x["id"] for x in rows if (x.get("state") or "").endswith("COMPLETED")
            and (x.get("type") or "").endswith("PUBLIC")]


def fetch(ep: str) -> dict | str:
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run(["kaggle", "competitions", "replay", ep, "-p", td, "-q"],
                           capture_output=True, text=True, timeout=300)
        files = list(Path(td).glob("*.json"))
        if not files:
            return f"{ep}: no replay ({(r.stderr or r.stdout)[-200:].strip()})"
        return ce.reduce_episode(files[0])


def pull(subs: list[str], workers: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in subs:
        path = OUT / f"{sub}.jsonl"
        have = {json.loads(l)["ep"] for l in path.open()} if path.exists() else set()
        todo = [e for e in episodes(sub) if int(e) not in have]
        print(f"{sub}: {len(have)} kept, {len(todo)} to pull", flush=True)
        with ThreadPoolExecutor(workers) as ex, path.open("a") as f:
            for i, row in enumerate(ex.map(fetch, todo), 1):
                if isinstance(row, dict):
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                else:
                    print(row, flush=True)
                if i % 50 == 0:
                    print(f"{sub}: {i}/{len(todo)}", flush=True)


def report(subs: list[str]) -> None:
    from census_report import label  # loads the SDK card table
    for sub in subs:
        path = OUT / f"{sub}.jsonl"
        rows = [json.loads(l) for l in path.open()] if path.exists() else []
        opp = Counter()
        res = defaultdict(lambda: [0, 0])     # match wins, matches
        games = defaultdict(lambda: [0, 0])   # game wins, games
        mine = Counter()
        for r in rows:
            if OUR_TEAM not in r["teams"]:
                continue
            me = r["teams"].index(OUR_TEAM)
            o = label(r["decks"][1 - me])
            mine[label(r["decks"][me])] += 1
            opp[o] += 1
            res[o][1] += 1
            res[o][0] += (r["rewards"][me] or 0) > (r["rewards"][1 - me] or 0)
            for g in r["games"]:
                if g["w"] in (0, 1):
                    games[o][1] += 1
                    games[o][0] += g["w"] == me
        n = sum(opp.values())
        print(f"\n{sub}: {n} matches, our deck {dict(mine)}")
        print(f"  {'opponent deck':<34}{'share':>7}{'matches won':>14}{'games won':>12}")
        for o, c in opp.most_common():
            mw, mn = res[o]
            gw, gn = games[o]
            print(f"  {o:<34}{c / n:>7.1%}{f'{mw}/{mn}':>14}{(gw / gn if gn else 0):>12.1%}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("pull", "report"))
    ap.add_argument("subs", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.mode == "pull":
        pull(a.subs, a.workers)
    report(a.subs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
