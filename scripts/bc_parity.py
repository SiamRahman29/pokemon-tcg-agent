"""Score every decision of some replay files with a BC policy net; save, or compare to a save.

Guards changes to the BC feature/inference code: record before, change, compare.

    python -X utf8 scripts/bc_parity.py save  ref.json  replays/sample [--net out/policy_v5_s2.npz]
    python -X utf8 scripts/bc_parity.py check ref.json  replays/sample [--net ...]

2026-12-04: raising N_CARD_IDS 1300 -> 1432 and N_ATTACK_IDS 1600 -> 1756 left
v5_s2 bit-identical (max |diff| 0.0) over 509 decisions of two Playground
matches whose boards held ids up to 1413.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for sub in ("src", "agents", ""):
    sys.path.insert(0, str(ROOT / sub) if sub else str(ROOT))

from ptcg.env import sdk  # noqa: E402

sdk.load()
from sa import policynet  # noqa: E402


def decisions(dirs: list[str]):
    for d in dirs:
        for f in sorted(Path(d).glob("*.json")):
            if not f.stem.isdigit():
                continue
            frames = json.loads(f.read_text(encoding="utf-8"))["steps"][0][0].get("visualize") or []
            for i, v in enumerate(frames):
                o = v.get("obs")
                if (o and o.get("current") and o.get("select") and o["current"]["result"] == -1
                        and len(o["select"].get("option") or []) >= 2):
                    yield f"{f.stem}:{i}", o


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("save", "check"))
    ap.add_argument("ref")
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--net", default=str(ROOT / "out" / "policy_v5_s2.npz"))
    args = ap.parse_args()
    net = policynet.load(args.net)
    out = {k: np.asarray(net.scores(o), np.float64).tolist() for k, o in decisions(args.dirs)}
    if args.mode == "save":
        Path(args.ref).write_text(json.dumps(out))
        print(f"saved {len(out)} decisions")
        return 0
    ref = json.loads(Path(args.ref).read_text())
    missing = set(ref) - set(out)
    diff = max((float(np.max(np.abs(np.asarray(s) - out[k]))) for k, s in ref.items() if k in out and s),
               default=0.0)
    print(f"compared {len(ref) - len(missing)} decisions, {len(missing)} missing; max |diff| {diff}")
    return 1 if missing or diff > 1e-6 else 0


if __name__ == "__main__":
    sys.exit(main())
