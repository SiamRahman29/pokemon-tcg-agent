"""Check the native forward pass (tx.native) against NumPy on teacher positions.

    python -X utf8 scripts/tx_native_check.py --model out/tx_model0/model.npz \
        --games out/teacher --deck dragapult_pg

Builds txnative.cpp with this machine's g++, replays up to --positions
decisions from the teacher archives (*.jsonl.gz, searched recursively), and
compares logits and Value from both passes. Top-1 disagreements count only
when NumPy's best two logits are more than --tie apart: exact ties may break
either way. Exits 1 if any tolerance fails, so a kernel step can gate on it.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "agents"), str(ROOT / "src"), str(ROOT)]

import numpy as np  # noqa: E402

from tx.deck import engine_tables, for_deck_module  # noqa: E402
from tx.features import Encoder  # noqa: E402
from tx.native import NativeTransformer, backend  # noqa: E402
from tx.numpy_policy import NumpyTransformer  # noqa: E402


def positions(root: Path, limit: int):
    """Decision observations from the archives under root, up to limit."""
    n = 0
    for path in sorted(root.rglob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                if '"type":"decision"' not in line:
                    continue
                yield json.loads(line)["observation"]
                n += 1
                if n >= limit:
                    return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path, help="exported model.npz, or a dir holding one")
    ap.add_argument("--games", required=True, type=Path, help="dir searched for teacher *.jsonl.gz")
    ap.add_argument("--deck", default="dragapult_pg")
    ap.add_argument("--positions", type=int, default=1000)
    ap.add_argument("--logit-tol", type=float, default=1e-4)
    ap.add_argument("--value-tol", type=float, default=1e-5)
    ap.add_argument("--tie", type=float, default=1e-4)
    a = ap.parse_args()

    model = a.model if a.model.suffix == ".npz" else next(a.model.rglob("model.npz"))
    ref, nat = NumpyTransformer(model), NativeTransformer(model)
    print(f"model {model}  backend {backend()}")
    enc = Encoder.for_contract(for_deck_module(a.deck), engine_tables()[0], ref.header["contract"])
    archetypes = bool(ref.header["contract"].get("opponent_archetypes"))

    cases = []
    for i, o in enumerate(positions(a.games, a.positions)):
        if len(o["select"]["option"]) < 2:
            continue
        arch = (i % 17 if i % 17 < 16 else None) if archetypes else None
        t = enc.tokenize(o, archetype=arch) if archetypes else enc.tokenize(o)
        pre = [] if o["select"]["maxCount"] < 2 or o["select"]["minCount"] > 0 else [0]
        pre = pre if len(enc.options_for(o, pre)) > 1 else []
        cases.append((t, enc.with_prefix(t, o, pre)))
    if not cases:
        print("no positions found")
        return 1

    worst_l = worst_v = 0.0
    ties = real = 0
    for t, cur in cases:
        la, va = ref.evaluate(ref.encode(t), cur)
        lb, vb = nat.evaluate(nat.encode(t), cur)
        fin = np.isfinite(la)
        if not (fin == np.isfinite(lb)).all():
            print("legal-option masks differ")
            return 1
        worst_l = max(worst_l, float(np.abs(la[fin] - lb[fin]).max()))
        worst_v = max(worst_v, abs(va - vb))
        if np.argmax(la) != np.argmax(lb):
            top2 = np.sort(la[fin])[-2:]
            if top2[1] - top2[0] <= a.tie:
                ties += 1
            else:
                real += 1
    print(f"{len(cases)} positions: max |logit diff| {worst_l:.2e}, max |value diff| {worst_v:.2e}, "
          f"top-1 differences {ties} at ties, {real} not at ties")

    for name, m in (("numpy", ref), ("native", nat)):
        t0 = time.perf_counter()
        for t, cur in cases:
            m.evaluate(m.encode(t), cur)
        print(f"{name}: {(time.perf_counter() - t0) / len(cases) * 1e3:.3f} ms per encode+evaluate")

    ok = worst_l <= a.logit_tol and worst_v <= a.value_tol and real == 0
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
