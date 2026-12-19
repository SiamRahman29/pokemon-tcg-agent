"""Did a population round make a deck stronger against other decks?

Plays a deck's round-1 and round-2 models against the same fixed panel, the
round-1 models of the other decks (Dragapult: run 3 c220) plus the BC pilots
for Alakazam and Lopunny, and the two versions head to head. The panel score
is weighted by ladder share (run_config.PANEL_WEIGHT, the deck's own share
left out). User, 2026-12-18: the pool scores of different rounds are not
comparable because the pools changed, so this panel never changes.

    python -X utf8 scripts/round_compare.py lucario            # play, then report
    python -X utf8 scripts/round_compare.py lucario --report   # report only

Archives go to out/arena/roundcmp/<deck>/, not the permanent archive.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_config as rc  # noqa: E402

# The collectors' C++ forward pass, as ckpt_eval uses: ~2x faster games, logits
# within ~1e-5 of NumPy (the tie tolerance). Inherited by every arena.py child.
os.environ.setdefault("TX_BACKEND", "native")

M = "out/arena_models"
BC = f"net={rc.PILOT_NET},{rc.PURE_NET}"
PANEL = {  # deck tag -> (spec, deck module), every one frozen at round 1
    "lucario": (f"tx:{M}/panel_lucario_r1.npz", rc.POP["lucario"]),
    "dragapult": (f"tx:{M}/run3_c0220.npz", rc.POP["dragapult"]),
    "ogerpon": (f"tx:{M}/panel_ogerpon_r1.npz", rc.POP["ogerpon"]),
    "excadrill": (f"tx:{M}/panel_excadrill_r1.npz", rc.POP["excadrill"]),
    "hydrapple": (f"tx:{M}/panel_hydrapple_r1.npz", rc.POP["hydrapple"]),
    "banette": (f"tx:{M}/panel_banette_r1.npz", rc.POP["banette"]),
    "alakazam": (f"bc:meta_alakazam,{BC}", "alakazam_pg"),
    "lopunny": (f"bc:meta_lopunny,{BC}", "mega_lopunny_pg"),
}
CHUNK = 25  # paired matches per arena process


def wilson(s: float, n: int) -> tuple[float, float, float]:
    p, z = s / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, c - h, c + h


def pairings(tag: str, r1: str, r2: str):
    deck = rc.POP[tag]
    for opp, (spec, odeck) in PANEL.items():
        if opp == tag:
            continue
        for ver, me in (("r1", r1), ("r2", r2)):
            yield f"{ver}_vs_{opp}", me, deck, spec, odeck
    yield "r2_vs_r1", r2, deck, r1, deck


def play(tag: str, r1: str, r2: str, matches: int, workers: int, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for name, me, deck, spec, odeck in pairings(tag, r1, r2):
        for k in range(0, matches, CHUNK):
            jobs.append((name, k, me, deck, spec, odeck, min(CHUNK, matches - k)))

    def run(job):
        name, k, me, deck, spec, odeck, n = job
        arc = out / f"{name}.{k:04d}.jsonl"
        if arc.exists() and sum(1 for _ in arc.open()) >= 2 * n:
            return
        arc.unlink(missing_ok=True)
        r = subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts/arena.py"), "play",
                            me, spec, "--deck-a", deck, "--deck-b", odeck, "--matches", str(n),
                            "--archive", str(arc)], capture_output=True, text=True)
        if r.returncode:
            print(f"{name}.{k}: failed: {r.stderr[-300:]}", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        for i, _ in enumerate(ex.map(run, jobs), 1):
            if i % 20 == 0 or i == len(jobs):
                print(f"{tag}: {i}/{len(jobs)} chunks", flush=True)


def report(tag: str, r1: str, r2: str, out: Path) -> dict:
    tally: dict[str, list[float]] = {}
    for name, me, *_ in pairings(tag, r1, r2):
        s = n = 0
        for f in sorted(out.glob(f"{name}.*.jsonl")):
            for line in f.open():
                g = json.loads(line)
                seat = 0 if g["agent0"].startswith(me + "#") else 1
                assert g[f"agent{seat}"].startswith(me + "#"), (f, me)
                s += 0.5 if g["winner"] == 2 else float(g["winner"] == seat)
                n += 1
        tally[name] = [s, n]
    w = {o: rc.PANEL_WEIGHT[o] for o in PANEL if o != tag}
    rows, panel = [], {}
    print(f"\n{tag}: round 1 {r1.split('/')[-1]} vs round 2 {r2.split('/')[-1]}")
    print(f"{'opponent':<11}{'weight':>7}{'round 1':>22}{'round 2':>22}{'change':>9}")
    for opp in w:
        a, b = tally[f"r1_vs_{opp}"], tally[f"r2_vs_{opp}"]
        if not a[1] or not b[1]:
            continue
        p1, p2 = wilson(*a), wilson(*b)
        rows.append(dict(opponent=opp, weight=w[opp], games=a[1], r1=p1[0], r2=p2[0]))
        print(f"{opp:<11}{w[opp]:>7}{p1[0]:>8.3f} [{p1[1]:.3f}, {p1[2]:.3f}]"
              f"{p2[0]:>8.3f} [{p2[1]:.3f}, {p2[2]:.3f}]{p2[0] - p1[0]:>+9.3f}")
    for ver in ("r1", "r2"):
        tw = sum(r["weight"] for r in rows)
        mean = sum(r["weight"] * r[ver] for r in rows) / tw
        se = math.sqrt(sum((r["weight"] / tw) ** 2 * r[ver] * (1 - r[ver]) / r["games"]
                           for r in rows))
        panel[ver] = (mean, se)
    d = panel["r2"][0] - panel["r1"][0]
    dse = math.hypot(panel["r1"][1], panel["r2"][1])
    for ver in ("r1", "r2"):
        m, se = panel[ver]
        print(f"panel {ver}: {m:.3f} [{m - 1.96 * se:.3f}, {m + 1.96 * se:.3f}]")
    print(f"panel change: {d:+.3f} [{d - 1.96 * dse:+.3f}, {d + 1.96 * dse:+.3f}]")
    h = tally["r2_vs_r1"]
    if h[1]:
        p = wilson(*h)
        print(f"round 2 vs round 1 head to head: {p[0]:.3f} [{p[1]:.3f}, {p[2]:.3f}] over {h[1]} games")
    res = dict(deck=tag, r1=r1, r2=r2, rows=rows, panel=panel, change=(d, dse),
               head_to_head=tally["r2_vs_r1"])
    (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("deck", choices=sorted(rc.POP))
    ap.add_argument("--r1", help="round-1 model (default: panel_<deck>_r1.npz)")
    ap.add_argument("--r2", help="round-2 model (default: pop_<deck>.npz)")
    ap.add_argument("--matches", type=int, default=400, help="paired matches per pairing")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--report", action="store_true", help="only summarize what has been played")
    a = ap.parse_args()
    r1 = f"tx:{a.r1 or f'{M}/panel_{a.deck}_r1.npz'}"
    r2 = f"tx:{a.r2 or f'{M}/pop_{a.deck}.npz'}"
    if a.deck == "dragapult" and not a.r1:
        r1 = f"tx:{M}/run3_c0220.npz"
    out = ROOT / "out/arena/roundcmp" / a.deck
    if not a.report:
        play(a.deck, r1, r2, a.matches, a.workers, out)
    report(a.deck, r1, r2, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
