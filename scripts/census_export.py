"""Turn census rows into the files the meta dashboard reads, for any span of days.

    python -X utf8 scripts/census_export.py out/census/2026-*/*.jsonl.gz \\
        --lb out/census/lb/*.csv --out out/census/dash

Each file is `{rows, meta}` JSON; `meta` carries this script's own text, so a
reader can see how every number was cut from the match rows.

Ratings drift over a season (the feed's median match was ~500 on launch day and
~1,280 two months later), so "the top" is relative here: a match is in a day's
TOP FIFTH when its weaker agent's rating is in the top 20% of that day's feed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from census_report import label, load, wilson  # noqa: E402

# Archetypes the run-1 PPO opponent pool had a bot for (decks/ labelled by the
# same signature as the census), plus our own deck.
POOL = {
    "Marnie's Grimmsnarl ex": "our deck",
    "Alakazam": "rule bot",
    "Archaludon ex": "rule bot",
    "Crustle": "rule bot",
    "Dragapult ex": "rule bot",
    "Iono’s Bellibolt ex": "rule bot",
    "Mega Lucario ex": "rule bots (v10, lucario)",
    "Mega Abomasnow ex": "rule bot",
}
US = "Scio"
OTHER = "Other"


def r4(x):
    return None if x is None else round(x, 4)


def rate(w: int, n: int):
    return r4(w / n) if n else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", nargs="+", type=Path)
    ap.add_argument("--lb", type=Path, help="leaderboard CSV, for scores and our rank")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--track", type=float, default=0.03,
                    help="an archetype gets its own series if its share reaches this in any week")
    ap.add_argument("--recent", type=int, default=14,
                    help="days at the end used for matchups and teams' current deck")
    ap.add_argument("--top-frac", type=float, default=0.2)
    args = ap.parse_args()

    matches = load(args.rows)
    for m in matches:
        m["a"] = [label(m["decks"][0]), label(m["decks"][1])]
    days = sorted({m["date"] for m in matches})
    d0 = dt.date.fromisoformat(days[0])
    last = dt.date.fromisoformat(days[-1])
    week_of = {d: (d0 + dt.timedelta(days=7 * ((dt.date.fromisoformat(d) - d0).days // 7))).isoformat()
               for d in days}
    recent_from = (last - dt.timedelta(days=args.recent - 1)).isoformat()
    last7_from = (last - dt.timedelta(days=6)).isoformat()

    # Top fifth of each day, by the weaker agent's rating at match time.
    by_day_scores = defaultdict(list)
    for m in matches:
        if m.get("min_score") is not None:
            by_day_scores[m["date"]].append(m["min_score"])
    cut = {d: sorted(v)[int(len(v) * (1 - args.top_frac))] for d, v in by_day_scores.items()}
    for m in matches:
        m["top"] = m.get("min_score") is not None and m["min_score"] >= cut[m["date"]]

    # Which archetypes get their own series: a weekly share of --track somewhere.
    wk_seats: dict[str, Counter] = defaultdict(Counter)
    for m in matches:
        for a in m["a"]:
            wk_seats[week_of[m["date"]]][a] += 1
    tracked = {a for c in wk_seats.values() for a, n in c.items() if n / sum(c.values()) >= args.track}
    total = Counter(a for m in matches for a in m["a"])
    order = [a for a, _ in total.most_common() if a in tracked]

    def name(a: str) -> str:
        return a if a in tracked else OTHER

    meta = [
        {"label": "Source", "value": "Kaggle daily Playground episode datasets "
         f"{days[0]} to {days[-1]}, reduced by scripts/census_extract.py on Kaggle CPU "
         "notebooks; decks labelled by scripts/census_report.py"},
        {"label": "census_export.py", "value": Path(__file__).read_text(encoding="utf-8"),
         "type": "code", "lang": "python"},
    ]
    args.out.mkdir(parents=True, exist_ok=True)

    def write(fname: str, rows: list[dict]) -> None:
        (args.out / f"{fname}.json").write_text(
            json.dumps({"rows": rows, "meta": meta}, ensure_ascii=False), encoding="utf-8")
        print(f"{fname}: {len(rows)} rows")

    def tally(key):
        """Non-mirror games won / played, bucketed by key(match, seat)."""
        out = defaultdict(lambda: [0, 0])
        for m in matches:
            if m["a"][0] == m["a"][1]:
                continue
            for g in m["games"]:
                if g["w"] not in (0, 1):
                    continue
                for s in (0, 1):
                    k = key(m, s)
                    if k is not None:
                        out[k][1] += 1
                        out[k][0] += g["w"] == s
        return out

    # 1. Daily share of decks, tracked archetypes plus Other.
    day_seats: dict[str, Counter] = defaultdict(Counter)
    for m in matches:
        for a in m["a"]:
            day_seats[m["date"]][name(a)] += 1
    rows = []
    for d in days:
        n = sum(day_seats[d].values())
        for a in order + [OTHER]:
            rows.append({"date": d, "archetype": a, "share": r4(day_seats[d][a] / n),
                         "decks": day_seats[d][a]})
    write("share_by_day", rows)

    # 2. Weekly: share overall, share in the top fifth, game win rate.
    wk_all: dict[str, Counter] = defaultdict(Counter)
    wk_top: dict[str, Counter] = defaultdict(Counter)
    wk_days: dict[str, set] = defaultdict(set)
    for m in matches:
        w = week_of[m["date"]]
        wk_days[w].add(m["date"])
        for a in m["a"]:
            wk_all[w][name(a)] += 1
            if m["top"]:
                wk_top[w][name(a)] += 1
    wl = tally(lambda m, s: (week_of[m["date"]], name(m["a"][s])))
    rows = []
    for w in sorted(wk_all):
        na, nt = sum(wk_all[w].values()), sum(wk_top[w].values())
        for a in order + [OTHER]:
            gw, gn = wl[(w, a)]
            rows.append({"week": w, "days": len(wk_days[w]), "archetype": a,
                         "share": r4(wk_all[w][a] / na),
                         "top_share": r4(wk_top[w][a] / nt) if nt else None,
                         "games": gn, "game_win_rate": rate(gw, gn) if gn >= 100 else None})
    write("weekly", rows)

    # 3. Season table, one row per archetype with at least 0.2% of all decks.
    lists: dict[str, Counter] = defaultdict(Counter)
    teams_of: dict[str, Counter] = defaultdict(Counter)
    first, last_seen = {}, {}
    for m in matches:
        for s in (0, 1):
            a = m["a"][s]
            lists[a][tuple(m["decks"][s])] += 1
            teams_of[a][m["teams"][s] if s < len(m["teams"]) else "?"] += 1
            first[a] = min(first.get(a, m["date"]), m["date"])
            last_seen[a] = max(last_seen.get(a, m["date"]), m["date"])
    wl_all = tally(lambda m, s: m["a"][s])
    wl_last7 = tally(lambda m, s: m["a"][s] if m["date"] >= last7_from else None)
    lb, lb_rows = {}, []
    if args.lb:
        with args.lb.open(encoding="utf-8-sig", newline="") as fh:
            lb_rows = list(csv.DictReader(fh))
        lb = {r["TeamName"]: float(r["Score"]) for r in lb_rows}
    seats_total = sum(total.values())
    last7 = Counter(a for m in matches if m["date"] >= last7_from for a in m["a"])
    n7 = sum(last7.values())
    rows = []
    for a, n in total.most_common():
        if n / seats_total < 0.002:
            continue
        wk = {w: c[a] / sum(c.values()) for w, c in wk_seats.items()}
        peak_w = max(wk, key=wk.get)
        gw, gn = wl_all[a]
        lo, hi = wilson(gw, gn)
        rw, rn = wl_last7[a]
        pilots = [t for t, c in teams_of[a].items() if c >= 20]
        best = max(pilots, key=lambda t: lb.get(t, 0), default=None)
        rows.append({
            "archetype": a, "share": r4(n / seats_total),
            "last7_share": r4(last7[a] / n7) if n7 else None,
            "peak_week": peak_w, "peak_share": r4(wk[peak_w]),
            "first_seen": first[a], "last_seen": last_seen[a],
            "game_win_rate": rate(gw, gn), "ci_low": r4(lo), "ci_high": r4(hi), "games": gn,
            "last7_game_win_rate": rate(rw, rn) if rn >= 100 else None,
            "teams": len(teams_of[a]), "distinct_lists": len(lists[a]),
            "best_team": best, "best_team_score": lb.get(best) if best else None,
            "in_our_pool": POOL.get(a, "no"), "tracked": a in tracked,
        })
    write("archetypes", rows)

    # 4. Matchups over the recent window, between the decks most played there.
    recent = [m for m in matches if m["date"] >= recent_from]
    rc = Counter(a for m in recent for a in m["a"])
    top8 = [a for a, _ in rc.most_common(8)]
    mu = defaultdict(lambda: [0, 0])
    for m in recent:
        a0, a1 = m["a"]
        if a0 == a1:
            continue
        for g in m["games"]:
            if g["w"] in (0, 1):
                mu[(a0, a1)][1] += 1
                mu[(a0, a1)][0] += g["w"] == 0
                mu[(a1, a0)][1] += 1
                mu[(a1, a0)][0] += g["w"] == 1
    rows = []
    for i, a in enumerate(top8):
        for b in top8:
            w, n = mu[(a, b)]
            rows.append({"rank": i + 1, "archetype": a, "opponent": b, "games": n,
                         "game_win_rate": rate(w, n), "mirror": a == b})
    write("matchups", rows)

    # 5. Teams over the season, with the deck they play now.
    trec = defaultdict(lambda: {"w": 0, "n": 0, "arch": Counter(), "recent": Counter(), "days": set()})
    for m in matches:
        rw_ = m["rewards"] or [0, 0]
        for s in (0, 1):
            t = trec[m["teams"][s] if s < len(m["teams"]) else "?"]
            t["arch"][m["a"][s]] += 1
            t["days"].add(m["date"])
            if m["date"] >= recent_from:
                t["recent"][m["a"][s]] += 1
            if rw_[s] is not None and rw_[1 - s] is not None and rw_[s] != rw_[1 - s]:
                t["n"] += 1
                t["w"] += rw_[s] > rw_[1 - s]
    rows = []
    for team, t in trec.items():
        if t["n"] < 50:
            continue
        season = t["arch"].most_common()
        now = t["recent"].most_common(1)
        rows.append({
            "team": team, "lb_score": lb.get(team), "matches": t["n"],
            "match_win_rate": rate(t["w"], t["n"]),
            "deck_now": now[0][0] if now else None,
            "season_main": season[0][0],
            "season_main_share": r4(season[0][1] / sum(t["arch"].values())),
            "decks_tried": len([a for a, c in season if c >= 20]),
            "first_seen": min(t["days"]), "last_seen": max(t["days"]), "days_seen": len(t["days"]),
        })
    rows.sort(key=lambda r: -(r["lb_score"] or 0))
    write("teams", rows[:40])

    # 6. One-row summary.
    ours = next((r for r in lb_rows if r["TeamName"] == US), None)
    scores = sorted(float(r["Score"]) for r in lb_rows)
    fp = [g["w"] == g["first"] for m in matches for g in m["games"]
          if g["first"] in (0, 1) and g["w"] in (0, 1)]
    write("summary", [{
        "first_day": days[0], "last_day": days[-1], "days": len(days),
        "matches": len(matches), "games": sum(len(m["games"]) for m in matches),
        "archetypes_seen": len(total), "tracked_archetypes": len(order),
        "first_player_win_rate": r4(sum(fp) / max(1, len(fp))),
        "recent_from": recent_from,
        "our_deck_decks": total.get("Marnie's Grimmsnarl ex", 0),
        "our_rank": int(ours["Rank"]) if ours else None,
        "our_score": float(ours["Score"]) if ours else None,
        "ladder_teams": len(lb_rows),
        "ladder_median": scores[len(scores) // 2] if scores else None,
    }])


if __name__ == "__main__":
    main()
