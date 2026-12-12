"""Build `agents/tx/archetype_table.json`, the archetype identifier's statistics.

For every archetype in `tx.archetype.ARCHETYPES`, plus a catch-all "other":
  - prior: its share of census seats from --recent onward, floored, so
    archetypes that are rare on the ladder but in our pool can still be named;
  - presence: for each card, the fraction of the archetype's seats whose list
    contains it, as (n + 0.5) / (seats + 1);
  - default: the presence used for a card never seen in that archetype, floored
    at --floor so an unexpected tech card does not veto the right answer.

Seats come from the whole season's census rows (`out/census/*/*.jsonl.gz`),
labelled by `census_report.label`. Each deck module in --modules is also added
as --module-weight seats of its own label. That covers the PPO pool's rule-bot
decks, which the ladder barely plays.

    python -X utf8 scripts/build_archetype_table.py
"""
from __future__ import annotations

import argparse
import glob
import gzip
import importlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for sub in ("scripts", "agents", "src", ""):
    p = str(ROOT / sub) if sub else str(ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)

from census_report import label  # noqa: E402  (loads the SDK)
from tx.archetype import ARCHETYPES, OTHER, TABLE, Identifier  # noqa: E402

MODULES = ("dragapult_pg", "mega_excadrill_pg", "teal_mask_ogerpon_pg", "mega_lucario_pg",
           "mega_lopunny_pg", "alakazam_pg", "grimmsnarl", "crustle_v1", "archaludon_ex",
           "iono", "mega_abomasnow_ex", "mega_lucario_ex", "lucario_v10", "alakazam5",
           "dragapult_ex", "dragapult_dusknoir")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--census", default=str(ROOT / "out/census/2026-*/*.jsonl.gz"))
    ap.add_argument("--recent", default="2026-11-20", help="first day counted in the prior")
    ap.add_argument("--modules", nargs="*", default=list(MODULES))
    ap.add_argument("--module-weight", type=float, default=30.0)
    ap.add_argument("--prior-floor", type=float, default=0.005)
    ap.add_argument("--floor", type=float, default=1e-3)
    ap.add_argument("--out", default=str(TABLE))
    args = ap.parse_args()

    listed = set(ARCHETYPES)
    seats: Counter = Counter()                       # class -> weighted seats
    recent: Counter = Counter()                      # class -> recent seats
    has: dict[str, Counter] = defaultdict(Counter)   # class -> card -> weighted seats
    files = sorted(glob.glob(args.census))
    if not files:
        raise SystemExit(f"no census rows match {args.census}")
    for f in files:
        day = Path(f).parent.name
        for line in gzip.open(f, "rt"):
            r = json.loads(line)
            for deck in r["decks"]:
                name = label(deck)
                cls = name if name in listed else OTHER
                seats[cls] += 1
                if day >= args.recent:
                    recent[cls] += 1
                has[cls].update(set(deck))
    for mod in args.modules:
        counts = importlib.import_module(f"decks.{mod}").DECKLIST
        deck = sorted(c for c, n in counts.items() for _ in range(n))
        name = label(deck)
        if name not in listed:
            raise SystemExit(f"module {mod} labels as {name!r}, which is not in ARCHETYPES")
        seats[name] += args.module_weight
        for c in set(deck):
            has[name][c] += args.module_weight

    classes = list(ARCHETYPES) + [OTHER]
    missing = [c for c in classes if seats[c] == 0]
    if missing:
        raise SystemExit(f"no seats for {missing}")
    total_recent = sum(recent.values())
    raw = {c: max(args.prior_floor, recent[c] / total_recent) for c in classes}
    norm = sum(raw.values())
    table = dict(
        archetypes=list(ARCHETYPES),
        prior={c: raw[c] / norm for c in classes},
        default={c: max(args.floor, 0.5 / (seats[c] + 1)) for c in classes},
        presence={c: {str(card): round((n + 0.5) / (seats[c] + 1), 6)
                      for card, n in sorted(has[c].items())} for c in classes},
        seats={c: seats[c] for c in classes},
        source=dict(census_files=len(files), first=Path(files[0]).parent.name,
                    last=Path(files[-1]).parent.name, recent=args.recent,
                    modules=args.modules, module_weight=args.module_weight),
    )
    Path(args.out).write_text(json.dumps(table, ensure_ascii=False, sort_keys=True) + "\n",
                              encoding="utf-8")
    Identifier(table)  # the runtime loader accepts it
    for c in classes:
        print(f"{c:32s} seats {seats[c]:>9.0f}  prior {table['prior'][c]:.4f}  "
              f"cards {len(table['presence'][c])}")
    print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e3:.0f} kB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
