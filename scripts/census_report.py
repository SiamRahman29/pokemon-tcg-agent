"""Meta census over the rows `census_extract.py` produced: what the top of the
Playground ladder plays, how it does, and how that moved day by day.

    python -X utf8 scripts/census_report.py out/census/2026-1*/*.jsonl.gz \\
        --lb out/census/lb/*.csv --json out/census/summary.json

Decks are labelled with `p9_field_census._signature` from the FULL 60-card list
(the episode carries both lists), so these labels are exact, not the lower-bound
reconstruction p9 has to make from observed boards.

⚠ The daily episode feed only carries matches between highly rated agents
(daily median avg score ~1,280 against a ladder median ~700). Shares describe
the TOP of the ladder, the players we want to learn from, not the field an agent
at our rating is matched against.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from p9_field_census import _name, _signature, cdb  # noqa: E402  (loads the SDK)


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


_labels: dict[tuple, str] = {}


def label(deck: list[int]) -> str:
    key = tuple(deck)
    if key not in _labels:
        counts = Counter(c for c in deck if cdb.is_pokemon(c))
        sig = _signature(counts, dict(counts))
        # `_signature` ranks lines by copies, so a 4-4 support engine outranks a
        # 3-3 Mega attacker: Dunsparce/Dudunsparce fuelling Mega Lopunny ex, the
        # Beldum line beside Mega Excadrill ex. When the signature is not an ex
        # itself and the deck evolves a Mega ex in multiples, the Mega is what
        # the deck is: name it after the Mega and keep the engine in brackets.
        if not sig.endswith(" ex"):
            megas = [c for c, k in counts.most_common()
                     if k >= 2 and _name(c).startswith("Mega ") and not cdb.is_basic_pokemon(c)]
            if megas:
                sig = f"{_name(megas[0])} ({sig})"
        _labels[key] = sig
    return _labels[key]


BANDS = ((1400, "1400+"), (1250, "1250-1400"), (float("-inf"), "<1250"))


def band(r: dict) -> str:
    """Rating band of a match by its WEAKER seat, as the manifest recorded it."""
    lo = r.get("min_score")
    if lo is None:
        return "?"
    return next(name for floor, name in BANDS if lo >= floor)


def load(paths: list[Path]) -> list[dict]:
    rows, seen = [], set()
    for p in paths:
        # census_extract copies the day's manifest next to its rows; it holds the
        # ratings each match was played at.
        scores = {}
        for m in p.parent.glob("*manifest.csv"):
            with m.open(encoding="utf-8-sig", newline="") as fh:
                for x in csv.DictReader(fh):
                    scores[int(x["episode_id"])] = float(x["min_score"])
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["ep"] in seen:     # a match can straddle two daily dumps
                    continue
                seen.add(r["ep"])
                r["min_score"] = scores.get(r["ep"])
                rows.append(r)
    return rows


def load_lb(path: Path | None) -> dict[str, float]:
    if not path:
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return {r["TeamName"]: float(r["Score"]) for r in csv.DictReader(fh)}


def decklist(deck: tuple) -> list[tuple[int, str, int]]:
    return sorted(((k, _name(c), c) for c, k in Counter(deck).items()),
                  key=lambda t: (not cdb.is_pokemon(t[2]), -t[0], t[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+", type=Path)
    ap.add_argument("--lb", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--top", type=int, default=12, help="archetypes in the tables")
    args = ap.parse_args()

    rows = load(args.rows)
    lb = load_lb(args.lb)
    days = sorted({r["date"] for r in rows})
    print(f"{len(rows)} matches over {len(days)} days ({days[0]} .. {days[-1]}), "
          f"{sum(len(r['games']) for r in rows)} games\n")

    seat_share = Counter()                       # archetype -> deck-seats
    band_share: dict[str, Counter] = defaultdict(Counter)
    band_wl: dict[tuple, list] = defaultdict(lambda: [0, 0])
    day_share: dict[str, Counter] = defaultdict(Counter)
    g_wl = defaultdict(lambda: [0, 0])           # non-mirror games won / played
    m_wl = defaultdict(lambda: [0, 0])           # non-mirror matches won / played
    day_wl: dict[tuple, list] = defaultdict(lambda: [0, 0])
    mu = defaultdict(lambda: [0, 0])             # (a, b) -> a's games won / played
    lists: dict[str, Counter] = defaultdict(Counter)
    teams_of: dict[str, Counter] = defaultdict(Counter)
    team_rec = defaultdict(lambda: {"arch": Counter(), "w": 0, "n": 0, "days": set()})
    first_w = [0, 0]
    turns = []

    for r in rows:
        a = [label(r["decks"][0]), label(r["decks"][1])]
        for s in (0, 1):
            seat_share[a[s]] += 1
            day_share[r["date"]][a[s]] += 1
            band_share[band(r)][a[s]] += 1
            lists[a[s]][tuple(r["decks"][s])] += 1
            team = r["teams"][s] if s < len(r["teams"]) else "?"
            teams_of[a[s]][team] += 1
            t = team_rec[team]
            t["arch"][a[s]] += 1
            t["days"].add(r["date"])
            rw = r["rewards"] or [0, 0]
            if rw[s] is not None and rw[1 - s] is not None and rw[s] != rw[1 - s]:
                t["n"] += 1
                t["w"] += rw[s] > rw[1 - s]
                if a[0] != a[1]:
                    m_wl[a[s]][1] += 1
                    m_wl[a[s]][0] += rw[s] > rw[1 - s]
        for g in r["games"]:
            if g["w"] not in (0, 1):
                continue
            turns.append(g["turns"])
            if g["first"] in (0, 1):
                first_w[1] += 1
                first_w[0] += g["w"] == g["first"]
            if a[0] == a[1]:
                continue
            for s in (0, 1):
                won = g["w"] == s
                g_wl[a[s]][1] += 1
                g_wl[a[s]][0] += won
                day_wl[(r["date"], a[s])][1] += 1
                day_wl[(r["date"], a[s])][0] += won
                band_wl[(band(r), a[s])][1] += 1
                band_wl[(band(r), a[s])][0] += won
                mu[(a[s], a[1 - s])][1] += 1
                mu[(a[s], a[1 - s])][0] += won

    total = sum(seat_share.values())
    top = [a for a, _ in seat_share.most_common(args.top)]

    print(f"first player wins {first_w[0] / max(first_w[1], 1):.1%} of {first_w[1]} games; "
          f"median game length {sorted(turns)[len(turns) // 2] if turns else 0} turns\n")

    print("=== archetypes: share of deck-seats, non-mirror game and match win rate ===")
    print(f"  {'share':>6} {'game%':>6} {'95% CI':>13} {'match%':>7} {'teams':>5}  archetype")
    for arch, n in seat_share.most_common(25):
        w, g = g_wl[arch]
        lo, hi = wilson(w, g)
        mw, mn = m_wl[arch]
        print(f"  {n / total:6.1%} {w / max(g, 1):6.1%} {lo:6.1%}-{hi:5.1%} "
              f"{mw / max(mn, 1):7.1%} {len(teams_of[arch]):5d}  {arch}")

    print("\n=== share by day (deck-seats) ===")
    print("  " + " ".join(f"{d[5:]:>6}" for d in days) + "  archetype")
    for arch in top:
        print("  " + " ".join(f"{day_share[d][arch] / max(sum(day_share[d].values()), 1):6.1%}"
                              for d in days) + f"  {arch}")
    print("  " + " ".join(f"{sum(day_share[d].values()) // 2:6d}" for d in days) + "  (matches)")

    print("\n=== non-mirror game win rate by day ===")
    for arch in top:
        cells = []
        for d in days:
            w, g = day_wl[(d, arch)]
            cells.append(f"{w / g:6.1%}" if g >= 30 else f"{'-':>6}")
        print("  " + " ".join(cells) + f"  {arch}")

    bands = [b for _, b in BANDS if band_share[b]]
    print("\n=== by rating band of the weaker seat: share / non-mirror game win rate ===")
    print("  " + " ".join(f"{b + ' (' + str(sum(band_share[b].values()) // 2) + ')':>17}"
                          for b in bands) + "  archetype")
    for arch in top:
        cells = []
        for b in bands:
            w, g = band_wl[(b, arch)]
            sh = band_share[b][arch] / max(sum(band_share[b].values()), 1)
            cells.append(f"{sh:7.1%} / {w / g:6.1%}" if g >= 30 else f"{sh:7.1%} /      -")
        print("  " + " ".join(f"{c:>17}" for c in cells) + f"  {arch}")

    print(f"\n=== matchups: row's game win rate vs column (n >= 30), top {min(8, len(top))} ===")
    short = top[:8]
    print("  " + " ".join(f"{a[:9]:>9}" for a in short))
    for a in short:
        cells = []
        for b in short:
            w, g = mu[(a, b)]
            cells.append(f"{'mirror':>9}" if a == b else
                         f"{w / g:8.0%}{'*' if g < 100 else ' '}" if g >= 30 else f"{'-':>9}")
        print("  " + " ".join(cells) + f"  {a}")
    print("  (* = fewer than 100 games)")

    print("\n=== top teams in the feed (leaderboard score now) ===")
    ranked = sorted(team_rec.items(), key=lambda kv: -lb.get(kv[0], 0))
    for team, t in ranked[:25]:
        archs = ", ".join(f"{a} {c}" for a, c in t["arch"].most_common(3))
        print(f"  {lb.get(team, float('nan')):7.1f}  {t['w']:3d}/{t['n']:<3d} "
              f"{len(t['days'])}d  {team}: {archs}")

    print("\n=== most played exact list per top archetype ===")
    for arch in top[:8]:
        deck, cnt = lists[arch].most_common(1)[0]
        print(f"\n--- {arch}: {len(lists[arch])} distinct lists, this one {cnt}x ---")
        print("  " + ", ".join(f"{k} {n}" for k, n, _ in decklist(deck)))

    if args.json:
        out = {
            "days": days,
            "matches": len(rows),
            "games": sum(len(r["games"]) for r in rows),
            "first_player_win": first_w[0] / max(first_w[1], 1),
            "archetypes": [{
                "name": a, "seats": n, "share": n / total,
                "game_w": g_wl[a][0], "game_n": g_wl[a][1],
                "match_w": m_wl[a][0], "match_n": m_wl[a][1],
                "teams": len(teams_of[a]),
                "top_teams": [{"team": tm, "seats": c, "lb": lb.get(tm)}
                              for tm, c in sorted(teams_of[a].items(),
                                                  key=lambda kv: -lb.get(kv[0], 0))[:8]],
                "by_day": {d: {"share": day_share[d][a] / max(sum(day_share[d].values()), 1),
                               "game_w": day_wl[(d, a)][0], "game_n": day_wl[(d, a)][1]}
                           for d in days},
                "lists": len(lists[a]),
                "top_list": [{"n": k, "name": nm, "id": c}
                             for k, nm, c in decklist(lists[a].most_common(1)[0][0])],
            } for a, n in seat_share.most_common(40)],
            "bands": {b: {a: {"share": band_share[b][a] / max(sum(band_share[b].values()), 1),
                              "game_w": band_wl[(b, a)][0], "game_n": band_wl[(b, a)][1]}
                          for a in top} for b in bands},
            "matchups": [{"a": a, "b": b, "w": w, "n": g} for (a, b), (w, g) in mu.items()],
            "teams": [{"team": tm, "lb": lb.get(tm), "w": t["w"], "n": t["n"],
                       "days": sorted(t["days"]), "arch": dict(t["arch"])}
                      for tm, t in ranked],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
